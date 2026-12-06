"""Checks the server environment before a long run:  python -m blockgen.check_env

Exits non-zero if something required is wrong (Python/PyTorch/CUDA versions, no GPU, no kernels for this GPU,
a failing 3D-convolution step), and warns about optional pieces.
"""
from __future__ import annotations

import importlib
import shutil
import sys

from .config import ROOT

EXPECTED = {"python": "3.11", "torch": "2.14.1", "torchvision": "0.29.1", "cuda": "12.6"}


def main() -> int:
    errors, warnings = [], []

    def report(ok, label, detail, required=True):
        mark = "ok  " if ok else ("FAIL" if required else "warn")
        print(f"[{mark}] {label}: {detail}")
        if not ok:
            (errors if required else warnings).append(label)

    py = ".".join(map(str, sys.version_info[:2]))
    report(py == EXPECTED["python"], "python", f"{sys.version.split()[0]} (expected {EXPECTED['python']})")

    try:
        import torch
    except ImportError:
        report(False, "torch", "not installed in this environment - create the .venv from requirements.txt (torch 2.14.1+cu126)")
        return 1
    import torchvision

    report(torch.__version__.split("+")[0] == EXPECTED["torch"], "torch", f"{torch.__version__} (expected {EXPECTED['torch']})")
    report(torchvision.__version__.split("+")[0] == EXPECTED["torchvision"], "torchvision",
           f"{torchvision.__version__} (expected {EXPECTED['torchvision']})")
    report(torch.version.cuda == EXPECTED["cuda"], "CUDA runtime", f"{torch.version.cuda} (expected {EXPECTED['cuda']})")

    if not torch.cuda.is_available():
        report(False, "GPU", "torch.cuda.is_available() is False (driver too old for this CUDA build, or no GPU visible)")
    else:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        report(True, "GPU", f"{name}, compute capability {cap[0]}.{cap[1]}, {mem:.0f} GiB, {torch.cuda.device_count()} device(s)")
        arch = torch.cuda.get_arch_list()
        report(f"sm_{cap[0]}{cap[1]}" in arch, "kernels for this GPU", f"build targets {arch}")
        try:   # one fp16 training step of the real architecture
            from .losses import vae_objective
            from .model import VAE3D, num_params
            torch.backends.cudnn.benchmark = True
            model = VAE3D().cuda()
            opt = torch.optim.Adam(model.parameters(), lr=3e-4)
            scaler = torch.amp.GradScaler("cuda")
            x = torch.randint(0, 256, (4, 32, 32, 32), device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out, mu, log_var, z = model(x)
            weights = {"joint": None, "type": None, "occ_pos_weight": torch.tensor(1.0, device="cuda")}
            loss, _, _ = vae_objective(model, out, x, mu, log_var, z, 1.0, 0.1, weights)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            report(bool(torch.isfinite(loss)), "VAE fp16 training step",
                   f"loss {loss.item():.0f}, {num_params(model) / 1e6:.2f}M parameters (midterm: 7.10M)")
        except Exception as exc:  # noqa: BLE001 - report anything the GPU stack throws
            report(False, "VAE fp16 training step", repr(exc))

    for module, required in [("numpy", True), ("scipy", True), ("matplotlib", True), ("tqdm", True),
                             ("huggingface_hub", True), ("sklearn", True), ("umap", False)]:
        try:
            mod = importlib.import_module(module)
            report(True, module, getattr(mod, "__version__", "installed"))
        except ImportError as exc:
            report(False, module, f"missing ({exc})", required=required)

    ckpt_path = ROOT / "vae_last.pt"
    if not ckpt_path.exists():
        report(False, "midterm checkpoint", f"{ckpt_path} not found (needed for the 'original' stage)", required=False)
    else:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            keys = sorted(ckpt) if isinstance(ckpt, dict) else type(ckpt).__name__
            hist = ckpt.get("history", {}) if isinstance(ckpt, dict) else {}
            report(True, "midterm checkpoint", f"{ckpt_path.name}: keys {keys}, epoch {ckpt.get('epoch')}, "
                   f"step {ckpt.get('step')}, {len(hist.get('val', []))} logged val epochs")
        except Exception as exc:  # noqa: BLE001
            report(False, "midterm checkpoint", f"safe loader rejected it ({exc.__class__.__name__}); "
                   "the 'original' stage will need --trust-checkpoint", required=False)

    free = shutil.disk_usage(ROOT).free / 1e9
    report(free > 10, "disk", f"{free:.0f} GB free under {ROOT} (data ~1.5 GB, a run ~1 GB)", required=False)

    try:
        from huggingface_hub import HfApi
        sha = HfApi().dataset_info("dream-cubed/DreamCubedHuman").sha
        report(True, "Hugging Face", f"reachable (dataset head {sha[:8]})", required=False)
    except Exception as exc:  # noqa: BLE001
        report(False, "Hugging Face", f"not reachable ({exc.__class__.__name__}); "
               "use prepare_data --local-mirror if the server has no internet", required=False)

    print()
    if errors:
        print("environment NOT ready:", ", ".join(errors))
        return 1
    print("environment ready" + (f" (warnings: {', '.join(warnings)})" if warnings else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
