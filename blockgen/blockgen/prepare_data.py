"""Step 2: build data/processed/ from the Dream-Cubed Human maps (a script version of data_processing.ipynb).

    python -m blockgen.prepare_data                 # download -> filter -> dedupe -> shard -> split, then verify
    python -m blockgen.prepare_data --list-only     # just list the remote files at the pinned revision
    python -m blockgen.prepare_data --local-mirror /path/with/human_map_chunks   # no internet on the server

Same pipeline, constants and seed as the notebook, with the dataset revision pinned. Resumable: files are marked
done only after their chunks are written to a shard. At the end the per-map counts and split sizes are compared
with Table 1 of the midterm report and written to data/processed/report.json.

Safety (unchanged from the notebook): only .npz files are fetched, each is checked to be a plain zip of .npy arrays,
arrays holding pickled objects are skipped without being read, and everything else is loaded with
allow_pickle=False. The dataset's .pt mapping files are pickles and are never downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import resolve

REPO_ID = "dream-cubed/DreamCubedHuman"
REPO_TYPE = "dataset"
# Revision the midterm data was built from. The raw human_map_chunks/ files are byte-identical at the newer
# head 29e4d90 (same paths and blob ids, checked 2026-11-23), but pinning keeps future rebuilds identical too.
REVISION = "2f0792558e3e2148dd4f8e0a1b69367133c4c330"
REMOTE_PREFIX = "human_map_chunks"

CHUNK = 32
AIR_ID = 5            # Dream-Cubed raw id for air
MIN_FILL = 0.01       # drop chunks with < 1% non-air blocks
MAX_FILL = 0.95       # drop chunks that are almost entirely solid
MIN_DISTINCT = 2      # drop chunks made of a single block type
SHARD_SIZE = 4096
PART_SIZE = 2048
MAX_VOCAB = 256       # air + the 254 most common block types + one "other" class -> uint8
MAX_CHUNKS_PER_MAP = None
SPLIT_FRACS = (0.8, 0.1, 0.1)
SEED = 0
UP_AXIS = 1
MAX_UNCOMPRESSED_BYTES = int(2e9)

# Table 1 of the midterm report: map -> (raw chunks, too solid, duplicates, kept)
MIDTERM_TABLE1 = {
    "ancient_empire": (61700, 0, 7681, 54019),
    "kingdom_of_sarano": (23646, 330, 530, 22786),
    "marethea": (22092, 0, 1777, 20315),
    "osirion": (65579, 3, 232, 65344),
    "sora_kingdom": (24186, 0, 1718, 22468),
    "the_5_bridges": (32583, 9, 2899, 29675),
}
MIDTERM_SPLITS = {"train": 170879, "val": 21531, "test": 22197}
MIDTERM_NUM_BLOCK_TYPES = 501   # "Air and the 254 most common of the 501 block types were kept"


@dataclass
class RemoteFile:
    path: str
    size: int


# ----------------------------------------------------------------------------------------------- helpers
def dir_size(path) -> int:
    path = Path(path)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def fmt(n) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def npy_header_dtype(fh):
    # Parse only the .npy header (a plain-text dict) to learn the dtype without touching the array data.
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        _, _, dtype = np.lib.format.read_array_header_1_0(fh)
    else:
        _, _, dtype = np.lib.format.read_array_header_2_0(fh)
    return dtype


def safe_load_npz(path) -> dict:
    path = Path(path)
    if path.suffix != ".npz" or not zipfile.is_zipfile(path):
        raise ValueError(f"{path} is not an .npz archive")
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        bad = [i.filename for i in infos
               if not i.filename.endswith(".npy") or "/" in i.filename or "\\" in i.filename or ".." in i.filename]
        if bad:
            raise ValueError(f"{path}: unexpected archive members {bad}")
        unpacked = sum(i.file_size for i in infos)
        if unpacked > MAX_UNCOMPRESSED_BYTES:
            raise ValueError(f"{path}: unpacks to {fmt(unpacked)}, over the {fmt(MAX_UNCOMPRESSED_BYTES)} guard")
        safe_keys = []
        for i in infos:
            with zf.open(i) as fh:
                if not npy_header_dtype(fh).hasobject:
                    safe_keys.append(i.filename[:-len(".npy")])
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in safe_keys}


def find_voxels(arrays):
    cands = {k: a for k, a in arrays.items()
             if a.ndim >= 3 and a.shape[-3:] == (CHUNK,) * 3 and a.dtype.kind in "iu"}
    if len(cands) != 1:
        summary = {k: (a.shape, str(a.dtype)) for k, a in arrays.items()}
        raise ValueError(f"expected exactly one 32^3 integer array, found {summary}")
    (key, vox), = cands.items()
    return key, vox.reshape(-1, CHUNK, CHUNK, CHUNK)


def chunk_hashes(vox):
    return np.array([int.from_bytes(hashlib.blake2b(c.tobytes(), digest_size=8).digest(), "little")
                     for c in vox], dtype=np.uint64)


class Budget:
    def __init__(self, data_dir: Path, limit_bytes: int):
        self.data_dir, self.limit = data_dir, limit_bytes

    def check(self, extra=0):
        used = dir_size(self.data_dir)
        if used + extra > self.limit:
            raise RuntimeError(f"storage budget exceeded: {fmt(used)} used + {fmt(extra)} needed > {fmt(self.limit)} "
                               "(raise it with --budget-gb)")
        return used


# ----------------------------------------------------------------------------------------------- 1. list
def list_remote(revision: str, local_mirror: Path | None):
    if local_mirror is not None:
        root = Path(local_mirror)
        files = [RemoteFile(p.relative_to(root).as_posix(), p.stat().st_size)
                 for p in (root / REMOTE_PREFIX).rglob("*.npz")]
        return sorted(files, key=lambda f: f.path), f"local:{root}"
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile
    api = HfApi()
    sha = api.dataset_info(REPO_ID, revision=revision).sha
    tree = api.list_repo_tree(REPO_ID, path_in_repo=REMOTE_PREFIX, recursive=True, repo_type=REPO_TYPE, revision=sha)
    all_files = [f for f in tree if isinstance(f, RepoFile)]
    skipped = [f.path for f in all_files if not f.path.endswith(".npz")]
    if skipped:
        print("ignoring non-.npz files:", skipped)
    files = [RemoteFile(f.path, f.size) for f in all_files if f.path.endswith(".npz")]
    return sorted(files, key=lambda f: f.path), sha


def group_by_map(files):
    files_by_map = defaultdict(list)
    for f in files:
        files_by_map[f.path.split("/")[1]].append(f)
    return files_by_map, sorted(files_by_map)


def make_downloader(raw_dir: Path, revision: str, local_mirror: Path | None, budget: Budget):
    def download(f: RemoteFile) -> Path:
        budget.check(extra=f.size)
        if not f.path.endswith(".npz"):
            raise ValueError(f"refusing to fetch non-.npz file {f.path}")
        if local_mirror is not None:
            dest = raw_dir / f.path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(local_mirror) / f.path, dest)
            return dest
        from huggingface_hub import hf_hub_download
        for attempt in range(5):
            try:
                return Path(hf_hub_download(REPO_ID, f.path, repo_type=REPO_TYPE, revision=revision, local_dir=raw_dir))
            except Exception as exc:  # noqa: BLE001 - network hiccups; retried below
                if attempt == 4:
                    raise
                wait = 10 * (attempt + 1)
                print(f"  download of {f.path} failed ({exc.__class__.__name__}: {exc}); retrying in {wait}s")
                time.sleep(wait)
        raise AssertionError("unreachable")
    return download


# ----------------------------------------------------------------------------------------------- 2. inspect
def inspect(vox):
    ids, counts = np.unique(vox, return_counts=True)
    order = np.argsort(-counts)
    top = {int(ids[i]): round(float(counts[i] / counts.sum()), 4) for i in order[:8]}
    print(f"inspect: {len(vox)} chunks, {len(ids)} distinct ids, id range [{ids.min()}, {ids.max()}]; most common {top}")
    if AIR_ID not in ids or int(ids[order[0]]) != AIR_ID:
        print(f"  WARNING: AIR_ID={AIR_ID} is not the most common id in this file - check the id table")
    solid = vox != AIR_ID
    for ax in range(3):
        other = tuple(a for a in range(4) if a != ax + 1)
        print(f"  axis {ax}: mean fill per layer", np.round(solid.mean(axis=other), 2)[::4],
              "<- up axis" if ax == UP_AXIS else "")


# ----------------------------------------------------------------------------------------------- 3. stream
def stream_to_shards(files_by_map, maps, shard_dir, raw_dir, download, budget, revision):
    progress_path = shard_dir / "progress.json"
    progress = (json.loads(progress_path.read_text()) if progress_path.exists()
                else {"revision": revision, "done": [], "file_stats": {}})
    if progress["revision"] != revision:
        raise SystemExit(f"{shard_dir} was built from revision {progress['revision']}, not {revision}; "
                         "rerun with --clean")
    progress.setdefault("file_stats", {})
    done = set(progress["done"])

    seen = set()
    for shard in shard_dir.glob("*/*.npz"):
        seen.update(safe_load_npz(shard)["hash"].tolist())
    print(f"resuming with {len(done)} files done, {len(seen)} chunks already kept")

    def flush(m, buf, pending):
        if buf["voxels"]:
            out = shard_dir / m
            out.mkdir(exist_ok=True)
            idx = len(list(out.glob("shard_*.npz")))
            np.savez_compressed(out / f"shard_{idx:04d}.npz", **{k: np.concatenate(v) for k, v in buf.items()})
        done.update(pending)
        progress["file_stats"].update(pending)
        progress["done"] = sorted(done)
        progress_path.write_text(json.dumps(progress))
        for v in buf.values():
            v.clear()
        pending.clear()

    inspected = False
    t0 = time.time()
    n_todo = sum(f.path not in done for m in maps for f in files_by_map[m])
    n_did = 0
    for m in maps:
        buf, pending = defaultdict(list), {}
        for file_id, f in enumerate(files_by_map[m]):
            if f.path in done:
                continue
            path = download(f)
            _, vox = find_voxels(safe_load_npz(path))
            path.unlink()
            if not inspected:
                inspect(vox)
                inspected = True

            if vox.max() >= 2**16 or vox.min() < 0:
                raise ValueError(f"{f.path}: block ids outside uint16 range")
            vox = vox.astype(np.uint16)
            solid = (vox != AIR_ID).reshape(len(vox), -1)
            fill = solid.mean(1)
            flat = vox.reshape(len(vox), -1)
            distinct = 1 + (flat != flat[:, :1]).any(1)    # 1 = single block type, 2 = more than one
            keep = (fill >= MIN_FILL) & (fill <= MAX_FILL) & (distinct >= MIN_DISTINCT)

            hashes = chunk_hashes(vox[keep])
            uniq = np.array([h not in seen for h in hashes.tolist()], dtype=bool)
            _, first = np.unique(hashes, return_index=True)     # also drop duplicates within this file
            within = np.zeros(len(hashes), bool)
            within[first] = True
            uniq &= within
            seen.update(hashes[uniq].tolist())

            pending[f.path] = {
                "map": m,
                "total": int(len(vox)),
                "empty": int((fill < MIN_FILL).sum()),
                "solid": int((fill > MAX_FILL).sum()),
                "single_type": int(((distinct < MIN_DISTINCT) & (fill >= MIN_FILL) & (fill <= MAX_FILL)).sum()),
                "dup": int((~uniq).sum()),
                "kept": int(uniq.sum()),
            }

            kept_idx = np.flatnonzero(keep)[uniq]
            buf["voxels"].append(vox[kept_idx])
            buf["hash"].append(hashes[uniq])
            buf["fill"].append(fill[kept_idx].astype(np.float32))
            buf["file_id"].append(np.full(len(kept_idx), file_id, np.int32))
            buf["chunk_idx"].append(kept_idx.astype(np.int32))

            n_did += 1
            rate = (time.time() - t0) / n_did
            print(f"  [{n_did}/{n_todo}] {f.path}: {pending[f.path]['kept']}/{len(vox)} kept "
                  f"(~{rate * (n_todo - n_did) / 60:.0f} min left)", flush=True)

            if sum(len(v) for v in buf["voxels"]) >= SHARD_SIZE:
                flush(m, buf, pending)
                budget.check()
        flush(m, buf, pending)

    for p in raw_dir.rglob("*.npz"):
        p.unlink()

    stats = {m: defaultdict(int) for m in maps}
    for s in progress["file_stats"].values():
        for k in ("total", "empty", "solid", "single_type", "dup", "kept"):
            stats[s["map"]][k] += s[k]
    print(f"\n{'map':20s} {'total':>8s} {'empty':>8s} {'solid':>8s} {'single':>8s} {'dup':>8s} {'kept':>8s}")
    for m in maps:
        s = stats[m]
        print(f"{m:20s} " + " ".join(f"{s[k]:8d}" for k in ("total", "empty", "solid", "single_type", "dup", "kept")))
    print("\nshards on disk:", fmt(dir_size(shard_dir)))
    return {m: dict(s) for m, s in stats.items()}


# ----------------------------------------------------------------------------------------------- 4. consolidate
def consolidate(files_by_map, maps, shard_dir, final_dir, budget, revision):
    shards = {m: sorted((shard_dir / m).glob("shard_*.npz")) for m in maps}

    hist = np.zeros(2**16, np.int64)
    index = {m: {"file_id": [], "shard": [], "row": []} for m in maps}
    for m in maps:
        for si, p in enumerate(shards[m]):
            d = safe_load_npz(p)
            hist += np.bincount(d["voxels"].ravel(), minlength=2**16)
            n = len(d["voxels"])
            index[m]["file_id"].append(d["file_id"])
            index[m]["shard"].append(np.full(n, si, np.int32))
            index[m]["row"].append(np.arange(n, dtype=np.int32))
        index[m] = {k: np.concatenate(v) if v else np.zeros(0, np.int32) for k, v in index[m].items()}

    present = np.flatnonzero(hist)
    present = present[present != AIR_ID]
    # Same call as the notebook. Block types with exactly equal counts may be ordered differently on another
    # machine/numpy build; that only permutes ids among equally frequent (equally weighted) classes.
    order = [AIR_ID] + present[np.argsort(-hist[present])].tolist()
    if MAX_VOCAB is not None and len(order) > MAX_VOCAB:
        vocab = order[:MAX_VOCAB - 1]
        other_id = MAX_VOCAB - 1
    else:
        vocab, other_id = order, None
    lut = np.full(2**16, other_id if other_id is not None else 0, np.uint16)
    lut[vocab] = np.arange(len(vocab))
    num_classes = len(vocab) + (other_id is not None)
    vox_dtype = np.uint8 if num_classes <= 256 else np.uint16
    coverage = hist[vocab].sum() / hist.sum()
    print(f"{len(order)} block types in the data; keeping {len(vocab)} ({coverage:.4%} of all blocks)"
          + (f", the rest -> 'other' id {other_id}" if other_id is not None else "")
          + f" | {num_classes} classes stored as {np.dtype(vox_dtype).name}")

    rng = np.random.default_rng(SEED)
    selection = {s: {} for s in ("train", "val", "test")}
    split_files = {}
    for m in maps:
        n_files = len(files_by_map[m])
        perm = rng.permutation(n_files)
        n_val = max(1, round(SPLIT_FRACS[1] * n_files))
        n_test = max(1, round(SPLIT_FRACS[2] * n_files))
        split_files[m] = {"test": perm[:n_test], "val": perm[n_test:n_test + n_val], "train": perm[n_test + n_val:]}
        rows = np.arange(len(index[m]["file_id"]))
        if MAX_CHUNKS_PER_MAP is not None and len(rows) > MAX_CHUNKS_PER_MAP:
            rows = np.sort(rng.choice(rows, MAX_CHUNKS_PER_MAP, replace=False))
        for s, fids in split_files[m].items():
            selection[s][m] = rows[np.isin(index[m]["file_id"][rows], fids)]
    budget.check(extra=dir_size(shard_dir) - dir_size(final_dir))

    def drain(out, buf, n_parts, final=False):
        cat = {k: np.concatenate(v) for k, v in buf.items()}
        n, start = len(cat["voxels"]), 0
        while n - start >= PART_SIZE or (final and start < n):
            sl = slice(start, start + PART_SIZE)
            np.savez_compressed(out / f"part_{n_parts:04d}.npz", **{k: v[sl] for k, v in cat.items()})
            n_parts += 1
            start += PART_SIZE
        for k in buf:
            buf[k] = [cat[k][start:]]
        return n_parts

    shutil.rmtree(final_dir, ignore_errors=True)
    split_sizes, split_per_map, split_parts = {}, {}, {}
    for split, per_map in selection.items():
        out = final_dir / split
        out.mkdir(parents=True)
        buf, n_parts = defaultdict(list), 0
        for label, m in enumerate(maps):
            rows = per_map[m]
            for si, p in enumerate(shards[m]):
                sel = index[m]["row"][rows[index[m]["shard"][rows] == si]]
                if len(sel) == 0:
                    continue
                d = safe_load_npz(p)
                buf["voxels"].append(lut[d["voxels"][sel]].astype(vox_dtype))
                buf["label"].append(np.full(len(sel), label, np.int64))
                for key in ("file_id", "chunk_idx", "fill"):
                    buf[key].append(d[key][sel])
                n_parts = drain(out, buf, n_parts)
        if buf["voxels"]:
            n_parts = drain(out, buf, n_parts, final=True)
        split_sizes[split] = int(sum(len(r) for r in per_map.values()))
        split_per_map[split] = {m: int(len(per_map[m])) for m in maps}
        split_parts[split] = n_parts
        print(f"{split:5s}: {split_sizes[split]:7d} chunks in {n_parts} parts, {fmt(dir_size(out))}", split_per_map[split])

    (final_dir / "vocab.json").write_text(json.dumps({
        "repo_id": REPO_ID,
        "revision": revision,
        "label_names": maps,
        "air_id": 0,
        "other_id": other_id,
        "num_classes": num_classes,
        "raw_block_ids": vocab,
        "block_counts": hist[vocab].tolist() + ([int(hist.sum() - hist[vocab].sum())] if other_id is not None else []),
        "voxel_dtype": np.dtype(vox_dtype).name,
        "up_axis": UP_AXIS,
        "splits": split_sizes,
        "filters": {"min_fill": MIN_FILL, "max_fill": MAX_FILL, "min_distinct": MIN_DISTINCT, "max_vocab": MAX_VOCAB,
                    "max_chunks_per_map": MAX_CHUNKS_PER_MAP, "split_fracs": SPLIT_FRACS, "seed": SEED},
    }, indent=1))
    return {
        "num_block_types": len(order),
        "kept_block_types": len(vocab),
        "vocab_coverage": float(coverage),
        "num_classes": num_classes,
        "splits": split_sizes,
        "split_per_map": split_per_map,
        "split_parts": split_parts,
        "split_files": {m: {s: sorted(int(i) for i in v) for s, v in d.items()} for m, d in split_files.items()},
    }


# ----------------------------------------------------------------------------------------------- 5. verify
def verify(report: dict) -> bool:
    print("\n=== comparison with the midterm report ===")
    ok_all = True
    stats = report.get("map_stats", {})
    print(f"{'map':20s} {'raw':>16s} {'too solid':>12s} {'duplicates':>14s} {'kept':>16s}")
    for m, (raw, solid, dup, kept) in MIDTERM_TABLE1.items():
        s = stats.get(m, {})
        got = (s.get("total"), s.get("solid"), s.get("dup"), s.get("kept"))
        cells = []
        for g, e in zip(got, (raw, solid, dup, kept)):
            cells.append(f"{g}/{e}" + ("" if g == e else "*"))
            ok_all &= g == e
        print(f"{m:20s} {cells[0]:>16s} {cells[1]:>12s} {cells[2]:>14s} {cells[3]:>16s}")
    for split, expected in MIDTERM_SPLITS.items():
        got = report["consolidate"]["splits"].get(split)
        ok_all &= got == expected
        print(f"split {split:5s}: {got} (midterm {expected}){'' if got == expected else '  <-- MISMATCH'}")
    n_types = report["consolidate"]["num_block_types"]
    print(f"block types in the data: {n_types} (midterm text: {MIDTERM_NUM_BLOCK_TYPES})"
          + ("" if n_types == MIDTERM_NUM_BLOCK_TYPES else "  <-- differs"))
    print("(got/expected; * marks a mismatch)")
    print("DATA MATCHES THE MIDTERM" if ok_all else "DATA DOES NOT MATCH THE MIDTERM - see the * entries above")
    return ok_all


# ----------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data", help="everything goes under here (default: <project>/data)")
    ap.add_argument("--revision", default=REVISION, help="dataset commit to build from (default: the midterm's)")
    ap.add_argument("--budget-gb", type=float, default=6.0, help="hard cap on the size of --data-root")
    ap.add_argument("--local-mirror", default=None,
                    help="read raw files from <dir>/human_map_chunks/<map>/*.npz instead of Hugging Face")
    ap.add_argument("--list-only", action="store_true", help="list the remote files and exit")
    ap.add_argument("--force", action="store_true", help="redo the split/consolidation even if data/processed exists")
    ap.add_argument("--clean", action="store_true", help="delete shards and processed data and start over")
    args = ap.parse_args()

    data_root = resolve(args.data_root)
    raw_dir, shard_dir, final_dir = data_root / "raw", data_root / "shards", data_root / "processed"
    local_mirror = Path(args.local_mirror).expanduser() if args.local_mirror else None

    files, revision = list_remote(args.revision, local_mirror)
    files_by_map, maps = group_by_map(files)
    print("dataset revision:", revision)
    for m in maps:
        print(f"  {m:20s} {len(files_by_map[m]):4d} files  {fmt(sum(f.size for f in files_by_map[m]))}")
    print(f"  {'TOTAL':20s} {len(files):4d} files  {fmt(sum(f.size for f in files))}")
    if args.list_only:
        return 0

    if args.clean:
        for d in (raw_dir, shard_dir, final_dir):
            shutil.rmtree(d, ignore_errors=True)
    for d in (raw_dir, shard_dir, final_dir):
        d.mkdir(parents=True, exist_ok=True)
    budget = Budget(data_root, int(args.budget_gb * 1e9))

    report_path = final_dir / "report.json"
    if (final_dir / "vocab.json").exists() and report_path.exists() and not args.force:
        report = json.loads(report_path.read_text())
        if report.get("revision") == revision:
            print(f"\n{final_dir} already built from this revision (use --force to rebuild)")
            return 0 if verify(report) else 2

    t0 = time.time()
    download = make_downloader(raw_dir, revision, local_mirror, budget)
    map_stats = stream_to_shards(files_by_map, maps, shard_dir, raw_dir, download, budget, revision)
    cons = consolidate(files_by_map, maps, shard_dir, final_dir, budget, revision)
    report = {"revision": revision, "map_stats": map_stats, "consolidate": cons,
              "minutes": round((time.time() - t0) / 60, 1)}
    report_path.write_text(json.dumps(report, indent=1))
    print(f"\ndata/ total: {fmt(dir_size(data_root))} (processed {fmt(dir_size(final_dir))}, "
          f"shards {fmt(dir_size(shard_dir))}); report written to {report_path}")
    return 0 if verify(report) else 2


if __name__ == "__main__":
    sys.exit(main())
