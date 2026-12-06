"""Experiment configuration: a flat dataclass loaded from a JSON file, with ``--set key=value`` overrides.

Every hyperparameter of the midterm run lives here, so the step-5 ablations (class weights, KL warm-up,
free bits, longer training) are just new JSON files or ``--set`` flags.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the project root (any folder name works)


def resolve(path: str | Path) -> Path:
    """Relative paths are taken relative to the project root, so scripts work from any directory."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


@dataclass
class Config:
    name: str = "baseline"
    data_dir: str = "data/processed"
    runs_dir: str = "runs"
    seed: int = 0
    # A fixed, already-trained checkpoint to evaluate instead of runs/<name>/ckpt_last.pt (e.g. "vae_last.pt",
    # the midterm weights). A config that sets this is for reproduce_midterm/evaluate only; train refuses it.
    checkpoint: str | None = None

    # optimisation
    batch_size: int = 32
    num_epochs: int = 10
    lr: float = 3e-4
    amp_dtype: str = "float16"          # "float16" (midterm run), "bfloat16", or "none"

    # model
    embed_dim: int = 16
    latent_dim: int = 256
    hidden_dims: list = field(default_factory=lambda: [32, 64, 128, 256])
    decoder: str = "joint"              # "joint" (one softmax over all blocks) or "factorized" (occupancy + type)
    latent_grid: int = 0                # 0 = one latent vector; g = a g^3 grid of latent_channels-dim vectors
    latent_channels: int = 4            # used when latent_grid > 0 (latent size = latent_channels * g^3)
    prior: str = "standard"             # "standard" N(0, I) or "vamp" (VampPrior)
    vamp_components: int = 64           # VampPrior pseudo-inputs
    vamp_res: int = 8                   # pseudo-input resolution, upsampled to 32^3

    # objective (Eq. 3 of the midterm report)
    max_beta: float = 1.0
    warmup_steps: int = 10000           # 0 disables the KL warm-up
    free_bits: float = 0.1              # 0 disables free bits
    class_weight_power: float = 0.5     # w_c ~ (p_c + eps)^-power; 0 gives plain (unweighted) cross-entropy
    class_weight_eps: float = 1e-4
    occ_pos_weight: float = 1.0         # factorized decoder: weight of "block present" in the occupancy BCE

    # data
    augment: bool = True                # random 90-degree rotation about the vertical axis + horizontal flip, per batch
    mix: int = 10                       # part files unpacked and shuffled together

    # bookkeeping
    log_every: int = 100                # steps between entries in history["train"]
    print_every: int = 500              # steps between progress lines in the log
    eval_batch_size: int = 32
    cudnn_benchmark: bool = True
    save_epoch_weights: bool = True     # also keep model weights after every epoch (~28 MB each)

    # smoke tests only (leave null for real runs)
    max_steps_per_epoch: int | None = None
    max_eval_batches: int | None = None

    @property
    def run_dir(self) -> Path:
        return resolve(self.runs_dir) / self.name

    @property
    def data_path(self) -> Path:
        return resolve(self.data_dir)

    @property
    def checkpoint_path(self) -> Path:
        return resolve(self.checkpoint) if self.checkpoint else self.run_dir / "ckpt_last.pt"

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text   # bare strings such as --set name=ablation_noweights


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    data = json.loads(resolve(path).read_text()) if path else {}
    known = {f.name for f in fields(Config)}
    for item in overrides or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        data[key.strip()] = _parse_value(value.strip())
    unknown = set(data) - known
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    return Config(**data)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/baseline.json", help="JSON config (relative to the project root)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set num_epochs=20 --set name=long")


def add_checkpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", default=None,
                        help="weights to load (default: the config's 'checkpoint', else runs/<name>/ckpt_last.pt)")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="load with torch.load(weights_only=False); only for a file you produced yourself, "
                             "if the safe loader rejects it")
