"""Small shared helpers: seeding, device, mixed precision, checkpoints, JSON."""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cuda_problem() -> str | None:
    """None if this PyTorch can run kernels on GPU 0, else a message saying which torch was loaded and why not."""
    where = (f"python {sys.executable}, torch {torch.__version__} (CUDA {torch.version.cuda}) "
             f"from {Path(torch.__file__).parent}")
    if not torch.cuda.is_available():
        return f"CUDA is not available ({where})"
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    try:
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        return (f"this PyTorch cannot run on {name} (sm_{major}{minor}): {str(exc).splitlines()[0]}. "
                f"It was built for {' '.join(torch.cuda.get_arch_list())}. Loaded: {where}. "
                "Install requirements.txt into the venv (torch 2.14.1+cu126), or point VENV=/path/to/venv at the right one.")
    return None


def get_device(allow_cpu: bool = False) -> torch.device:
    problem = cuda_problem()
    if problem is None:
        return torch.device("cuda")
    if torch.cuda.is_available() and not allow_cpu:
        raise SystemExit(problem)
    if not allow_cpu:
        raise SystemExit("CUDA is not available. Run `python -m blockgen.check_env`, or pass --allow-cpu for a smoke test.")
    return torch.device("cpu")


def autocast(device: torch.device, amp_dtype: str):
    enabled = device.type == "cuda" and amp_dtype != "none"
    dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=enabled)


def atomic_torch_save(obj, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().numpy())
    return obj


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=1))


def load_checkpoint(path: Path, device, trust: bool = False) -> dict:
    """Loads a checkpoint written by ``train.py`` or by train_vae.ipynb (both keep the weights under "model").

    The safe loader (weights_only=True) is used unless ``trust`` is set; it only unpickles tensors and plain
    containers, so a checkpoint file cannot run code.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"checkpoint {path} not found - train first, or pass --checkpoint")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=not trust)
    except Exception as exc:  # noqa: BLE001 - UnpicklingError and friends from the safe loader
        if trust:
            raise
        raise SystemExit(f"the safe loader rejected {path}: {exc}\n"
                         "If you produced this file yourself, rerun with --trust-checkpoint.") from exc
    if isinstance(ckpt, dict) and "model" not in ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        ckpt = {"model": ckpt}   # a bare state_dict
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise SystemExit(f"{path} does not look like a BlockGen checkpoint (no 'model' entry)")
    return ckpt
