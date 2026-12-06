"""Reading the processed chunks written by ``prepare_data`` (``data/processed/{train,val,test}/part_XXXX.npz``).

Each part holds up to 2,048 chunks (``voxels`` uint8 [n,32,32,32], 0 = air, axis 1 = up) plus ``label`` (source map,
evaluation only), ``file_id``, ``chunk_idx`` and ``fill``.
"""
from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


def load_info(data_dir: Path) -> dict:
    path = Path(data_dir) / "vocab.json"
    if not path.exists():
        raise SystemExit(f"{path} not found - run `python -m blockgen.prepare_data` first")
    return json.loads(path.read_text())


def list_parts(data_dir: Path, split: str) -> list[Path]:
    parts = sorted((Path(data_dir) / split).glob("part_*.npz"))
    if not parts:
        raise SystemExit(f"no part files in {Path(data_dir) / split}")
    return parts


def _load_group(paths):
    voxels, labels = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            voxels.append(d["voxels"])
            labels.append(d["label"])
    return np.concatenate(voxels), np.concatenate(labels)


def iterate_batches(data_dir, split, batch_size, shuffle=False, rng: np.random.Generator | None = None,
                    mix=10, max_batches=None):
    """Yields (uint8 voxels [B,32,32,32], int64 labels [B]) as CPU tensors.

    Same scheme as ``batches()`` in train_vae.ipynb: shuffle the part order, unpack ``mix`` parts at a time,
    shuffle their chunks together and cut batches. The next group is decompressed in a background thread
    while the current one is consumed. All randomness comes from ``rng``.
    """
    parts = list_parts(data_dir, split)
    if shuffle:
        rng = rng if rng is not None else np.random.default_rng()
        parts = [parts[i] for i in rng.permutation(len(parts))]
    groups = [parts[i:i + mix] for i in range(0, len(parts), mix)]
    yielded = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_load_group, groups[0])
        for gi in range(len(groups)):
            voxels, labels = future.result()
            if gi + 1 < len(groups):
                future = pool.submit(_load_group, groups[gi + 1])
            order = rng.permutation(len(voxels)) if shuffle else np.arange(len(voxels))
            for i in range(0, len(order), batch_size):
                idx = order[i:i + batch_size]
                yield torch.from_numpy(voxels[idx]), torch.from_numpy(labels[idx])
                yielded += 1
                if max_batches is not None and yielded >= max_batches:
                    return


def approx_num_batches(info: dict, split: str, batch_size: int, mix: int, part_size: int = 2048) -> int:
    n = info["splits"][split]
    n_parts = math.ceil(n / part_size)
    return math.ceil(n / batch_size) + math.ceil(n_parts / mix) - 1


def load_split(data_dir, split, max_chunks=None):
    """The whole split in file order (val/test are ~0.7 GB as uint8). Returns (voxels, labels)."""
    voxels, labels = _load_group(list_parts(data_dir, split))
    if max_chunks is not None:
        voxels, labels = voxels[:max_chunks], labels[:max_chunks]
    return voxels, labels


def augment(x: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """One random 90-degree rotation about the vertical axis and a random horizontal flip for the whole batch.

    x is [B, X, Y, Z] with Y (dim 2) vertical, exactly as in train_vae.ipynb. No vertical flips: gravity matters
    for the floating-block checks.
    """
    x = torch.rot90(x, rng.randint(0, 3), dims=(1, 3))
    if rng.random() < 0.5:
        x = torch.flip(x, dims=(1,))
    return x
