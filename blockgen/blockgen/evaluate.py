"""Step 4: evaluation of a trained run (the analyses planned in the midterm's timeline).

    python -m blockgen.evaluate                                  # all tasks, runs/baseline
    python -m blockgen.evaluate --tasks probe,interp             # a subset
    python -m blockgen.evaluate --config configs/midterm_original.json   # the midterm weights (vae_last.pt)

Tasks (outputs in runs/<name>/eval/):
  recon   reconstruction metrics on val and test                                   recon.json
  probe   logistic-regression probe on mu, scored with balanced accuracy, against
          a probe on block-type histograms (does the latent know more than the palette?)   probe.json, probe_confusion.png
  umap    UMAP of the validation latent means, coloured by source map              umap.png, umap.npz
  interp  linear vs spherical interpolation vs a naive voxel-wise blend over many
          chunk pairs: floating blocks, pieces, abruptness, latent norms           interp.json, interp_curves.png, interp_examples.png
  prior   chunks decoded from z ~ N(0, I) against the test split (fill, block mix,
          floating blocks)                                                         prior.json, prior_samples.png
  fid     render-based FID / precision / recall of prior samples, reconstructions and
          interpolation midpoints against rendered test chunks (val vs test = floor)   fid.json, fid_renders.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

from .config import add_checkpoint_args, add_config_args, load_config
from .data import load_info, load_split
from .losses import make_weights
from .metrics import (decode_ids, distribution_distances, encode_array, encode_stream, evaluate_recon,
                      structure_arrays, structure_summary)
from .model import build_model
from .utils import get_device, load_checkpoint, write_json
from .viz import image_grid, plt, scatter_by_label

TASKS = ["recon", "probe", "umap", "interp", "prior", "fid"]


# ------------------------------------------------------------------------------------------------ latent paths
def lerp(a, b, t):
    return (1 - t) * a + t * b


def slerp(a, b, t):
    """Spherical interpolation (White, 2016) between rows of a and b."""
    an, bn = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
    omega = torch.acos((an * bn).sum(-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7))
    so = torch.sin(omega)
    out = torch.sin((1 - t) * omega) / so * a + torch.sin(t * omega) / so * b
    return torch.where(so.abs() < 1e-6, lerp(a, b, t), out)


def naive_blend(a: np.ndarray, b: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    """Voxel-wise blend in data space: each voxel comes from b with probability t, else from a."""
    return np.where(rng.random(a.shape) < t, b, a)


def sample_pairs(labels: np.ndarray, n: int, rng: np.random.Generator, cross: bool):
    pairs = []
    while len(pairs) < n:
        i = int(rng.integers(len(labels)))
        pool = np.flatnonzero(labels != labels[i]) if cross else np.flatnonzero((labels == labels[i]) & (np.arange(len(labels)) != i))
        if len(pool):
            pairs.append((i, int(rng.choice(pool))))
    return np.array(pairs)


# ------------------------------------------------------------------------------------------------ tasks
def task_recon(ctx):
    out = {}
    for split in ("val", "test"):
        m, _, _ = evaluate_recon(ctx.model, ctx.cfg, split, ctx.weights, ctx.device)
        out[split] = m
        print(f"  {split}: " + ", ".join(f"{k} {v:.4g}" for k, v in m.items() if isinstance(v, float)))
    return out


def get_latents(ctx):
    path = ctx.out / "latents.npz"
    if path.exists() and not ctx.args.recompute:
        return dict(np.load(path))
    lat = {}
    for split in ("train", "val", "test"):
        t0 = time.time()
        e = encode_stream(ctx.model, ctx.cfg, split, ctx.device, with_hist=True, max_batches=ctx.args.max_batches)
        for k, v in e.items():
            lat[f"{k}_{split}"] = v.astype(np.uint16) if k == "hist" else v
        print(f"  encoded {split}: {len(e['mu'])} chunks in {time.time() - t0:.0f}s")
    np.savez(path, **lat)
    return lat


def task_probe(ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    lat = get_latents(ctx)
    names = ctx.info["label_names"]
    y = {s: lat[f"label_{s}"] for s in ("train", "val", "test")}
    features = {
        "latent_mu": {s: lat[f"mu_{s}"] for s in y},
        "block_histogram": {s: np.log1p(lat[f"hist_{s}"].astype(np.float32)) for s in y},
    }
    rng = np.random.default_rng(ctx.cfg.seed)
    train_idx = np.arange(len(y["train"]))
    if ctx.args.probe_max_train and len(train_idx) > ctx.args.probe_max_train:
        train_idx = np.sort(rng.choice(train_idx, ctx.args.probe_max_train, replace=False))
    counts = np.bincount(y["train"], minlength=len(names))
    if (counts[np.unique(y["train"][train_idx])] > 0).sum() < 2:
        print("  fewer than two source maps among the encoded training chunks; skipping the probe")
        return {"skipped": "fewer than two classes in the probe's training data"}
    out = {"chance_balanced_accuracy": 1 / len(names), "train_chunks_used": int(len(train_idx)),
           "train_class_counts": dict(zip(names, counts.tolist())), "probes": {}}
    confusions = {}
    for fname, f in features.items():
        t0 = time.time()
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(f["train"][train_idx], y["train"][train_idx])
        res = {}
        for s in ("val", "test"):
            pred = clf.predict(f[s])
            cm = confusion_matrix(y[s], pred, labels=range(len(names)))
            res[s] = {"balanced_accuracy": balanced_accuracy_score(y[s], pred), "accuracy": accuracy_score(y[s], pred),
                      "per_map_recall": dict(zip(names, (cm.diagonal() / np.maximum(cm.sum(1), 1)).tolist())),
                      "confusion": cm.tolist()}
            confusions[(fname, s)] = cm
        out["probes"][fname] = res
        print(f"  {fname:16s} balanced accuracy val {res['val']['balanced_accuracy']:.3f}, "
              f"test {res['test']['balanced_accuracy']:.3f} (chance {1 / len(names):.3f}; fit {time.time() - t0:.0f}s)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, fname in zip(axes, features):
        cm = confusions[(fname, "test")]
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set(xticks=range(len(names)), yticks=range(len(names)), xlabel="predicted", ylabel="true",
               title=f"{fname} probe, test (balanced acc {out['probes'][fname]['test']['balanced_accuracy']:.3f})")
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(names, fontsize=7)
    plt.tight_layout()
    fig.savefig(ctx.out / "probe_confusion.png", dpi=130)
    plt.close(fig)
    return out


def task_umap(ctx):
    try:
        import umap
    except ImportError:
        print("  umap-learn not installed; skipping")
        return {"skipped": "umap-learn not installed"}
    lat = get_latents(ctx)
    mu, labels = lat["mu_val"], lat["label_val"]
    t0 = time.time()
    emb = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=ctx.cfg.seed).fit_transform(mu)
    np.savez(ctx.out / "umap.npz", embedding=emb, label=labels)
    scatter_by_label(emb, labels, ctx.info["label_names"], ctx.out / "umap.png",
                     "UMAP of Latent Means (Validation Set)", "UMAP 1", "UMAP 2")
    print(f"  UMAP of {len(mu)} validation chunks in {time.time() - t0:.0f}s")
    return {"n": int(len(mu)), "n_neighbors": 15, "min_dist": 0.1}


def _path_stats(chunks: np.ndarray, up_axis: int) -> dict:
    """chunks [P, T, 32,32,32] -> per-(pair, t) structure arrays and per-step change."""
    p, t = chunks.shape[:2]
    s = structure_arrays(chunks.reshape(p * t, *chunks.shape[2:]), up_axis)
    s = {k: v.reshape(p, t) for k, v in s.items()}
    change = (chunks[:, 1:] != chunks[:, :-1]).reshape(p, t - 1, -1).mean(-1)
    s["step_change"] = change
    total = change.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s["abruptness"] = change.max(1) / total          # 1/(T-1) = perfectly even, 1 = one jump
    return s


def task_interp(ctx):
    cfg, args, device = ctx.cfg, ctx.args, ctx.device
    vox, labels = ctx.val
    names = ctx.info["label_names"]
    rng = np.random.default_rng(cfg.seed)
    ts = np.linspace(0, 1, args.interp_steps)
    groups = {"cross_map": sample_pairs(labels, args.n_pairs, rng, cross=True),
              "same_map": sample_pairs(labels, args.n_pairs, rng, cross=False)}
    first = {i: int(np.flatnonzero(labels == i)[0]) for i in range(len(names)) if (labels == i).any()}
    midterm_pair = (first.get(0), first.get(len(names) - 1))

    val_norm, _ = encode_array(ctx.model, vox[: min(len(vox), 4096)], device, cfg.amp_dtype)
    d = ctx.model.latent_dim
    out = {"t": ts, "latent_dim": d, "sqrt_d": float(np.sqrt(d)),
           "val_mu_norm_mean": float(val_norm.norm(dim=1).mean()), "val_mu_norm_std": float(val_norm.norm(dim=1).std()),
           "groups": {}}
    curves = {}
    for gname, pairs in groups.items():
        idx = np.unique(pairs.ravel())
        mu, _ = encode_array(ctx.model, vox[idx], device, cfg.amp_dtype)
        pos = {int(j): k for k, j in enumerate(idx)}
        a = mu[[pos[int(i)] for i in pairs[:, 0]]]
        b = mu[[pos[int(j)] for j in pairs[:, 1]]]
        res = {}
        for method in ("lerp", "slerp", "naive"):
            if method == "naive":
                brng = np.random.default_rng(cfg.seed + 1)
                chunks = np.stack([np.stack([naive_blend(vox[i], vox[j], t, brng) for t in ts]) for i, j in pairs])
                norms = np.full((len(pairs), len(ts)), np.nan)
            else:
                f = lerp if method == "lerp" else slerp
                z = torch.stack([f(a, b, float(t)) for t in ts], 1)               # [P, T, d]
                norms = z.norm(dim=-1).numpy()
                chunks = decode_ids(ctx.model, z.reshape(-1, z.shape[-1]), device, cfg.amp_dtype).reshape(
                    len(pairs), len(ts), *vox.shape[1:])
            s = _path_stats(chunks, ctx.info["up_axis"])
            s["z_norm"] = norms
            interior = slice(1, len(ts) - 1)
            res[method] = {
                "per_t": {k: np.nanmean(v, 0) for k, v in s.items() if v.ndim == 2},
                "interior_mean": {k: float(np.nanmean(v[:, interior])) for k, v in s.items()
                                  if v.ndim == 2 and k not in ("step_change",)},
                "abruptness_mean": float(np.nanmean(s["abruptness"])),
                "total_change_mean": float(s["step_change"].sum(1).mean()),
            }
            curves[(gname, method)] = res[method]["per_t"]
        out["groups"][gname] = {"n_pairs": int(len(pairs)), "methods": res}
        for method in res:
            im = res[method]["interior_mean"]
            print(f"  {gname:9s} {method:5s}: floating {im['floating_frac']:.4f}, ungrounded {im['ungrounded_frac']:.4f}, "
                  f"pieces {im['components']:.1f}, fill {im['fill']:.3f}, abruptness {res[method]['abruptness_mean']:.3f}")

    # curves (cross-map solid, same-map dashed)
    keys = [("fill", "fill"), ("floating_frac", "floating (enclosed) fraction"),
            ("ungrounded_frac", "ungrounded fraction"), ("components", "pieces per chunk"),
            ("step_change", "voxels changed since previous t"), ("z_norm", "||z||")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    colors = {"lerp": "C0", "slerp": "C1", "naive": "C2"}
    for ax, (k, title) in zip(axes.ravel(), keys):
        for (g, method), per_t in curves.items():
            x = ts[1:] if k == "step_change" else ts
            if np.all(np.isnan(per_t[k])):
                continue
            ax.plot(x, per_t[k], "-" if g == "cross_map" else "--", color=colors[method], label=f"{method} ({g})")
        if k == "z_norm":
            ax.axhline(np.sqrt(ctx.model.latent_dim), color="gray", lw=0.8, ls=":", label="sqrt(d)")
        ax.set(title=title, xlabel="t")
    axes[0, 0].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(ctx.out / "interp_curves.png", dpi=130)
    plt.close(fig)

    # example strips rendered with the voxel renderer: the midterm pair and two random cross-map pairs
    if ctx.renderer is not None and None not in midterm_pair:
        show_t = np.linspace(0, 1, 6)
        ex_pairs = [midterm_pair] + [tuple(p) for p in groups["cross_map"][:2]]
        imgs, titles = [], []
        for i, j in ex_pairs:
            mu, _ = encode_array(ctx.model, vox[[i, j]], device, cfg.amp_dtype)
            for method in ("lerp", "slerp", "naive"):
                if method == "naive":
                    brng = np.random.default_rng(cfg.seed + 1)
                    chunks = np.stack([naive_blend(vox[i], vox[j], t, brng) for t in show_t])
                else:
                    f = lerp if method == "lerp" else slerp
                    chunks = decode_ids(ctx.model, torch.stack([f(mu[0], mu[1], float(t)) for t in show_t]), device, cfg.amp_dtype)
                imgs.append(ctx.render_one_view(chunks))
                titles += [f"{method} {names[labels[i]][:10]}->{names[labels[j]][:10]} t={t:.1f}" for t in show_t]
        image_grid(np.concatenate(imgs), titles, len(show_t), ctx.out / "interp_examples.png",
                   "Interpolations: rows = lerp / slerp / naive blend for three pairs (first = midterm Figure 4 pair)")
    return out


def task_prior(ctx):
    cfg, device = ctx.cfg, ctx.device
    real, _ = ctx.test
    n = ctx.args.prior_n or len(real)
    gen = torch.Generator().manual_seed(cfg.seed)
    fake = decode_ids(ctx.model, ctx.model.sample_prior(n, gen), device, cfg.amp_dtype)
    t0 = time.time()
    out = {"n_generated": int(n), "n_real": int(len(real)),
           "distances": distribution_distances(real, fake, ctx.info["num_classes"]),
           "real": structure_summary(real, ctx.info["up_axis"]),
           "generated": structure_summary(fake, ctx.info["up_axis"])}
    print(f"  fill real {out['distances']['real_fill']:.3f} vs generated {out['distances']['fake_fill']:.3f}; "
          f"block TV distance {out['distances']['block_distance']:.3f}; floating real {out['real']['floating']:.4f} "
          f"vs generated {out['generated']['floating']:.4f} ({time.time() - t0:.0f}s)")
    if ctx.renderer is not None:
        image_grid(ctx.render_one_view(fake[:24]), [f"prior sample {i}" for i in range(24)], 6,
                   ctx.out / "prior_samples.png", "Chunks decoded from z ~ N(0, I) (rendered, view 1)")
    return out


def task_fid(ctx):
    from .fid import InceptionFeatures, frechet_distance, precision_recall
    cfg, args, device = ctx.cfg, ctx.args, ctx.device
    inception = InceptionFeatures(device, args.inception_weights)
    rng = np.random.default_rng(cfg.seed)
    test_vox, _ = ctx.test
    val_vox, val_labels = ctx.val
    n = min(args.fid_n, len(test_vox), len(val_vox))
    test_idx = np.sort(rng.choice(len(test_vox), n, replace=False))
    val_idx = np.sort(rng.choice(len(val_vox), n, replace=False))
    pairs = sample_pairs(val_labels, n, rng, cross=True)
    bs = args.render_batch

    def feats_of(chunks_fn, label):
        t0 = time.time()
        feats = []
        for i in range(0, n, bs):
            chunks = torch.from_numpy(np.ascontiguousarray(chunks_fn(i, min(i + bs, n))))
            feats.append(inception(ctx.renderer(chunks)))
        f = torch.cat(feats).numpy().astype(np.float64)
        print(f"  features {label:13s}: {len(f)} images in {time.time() - t0:.0f}s")
        return f

    def decoded(z_fn):
        return lambda i, j: decode_ids(ctx.model, z_fn(i, j), device, cfg.amp_dtype)

    gen = torch.Generator().manual_seed(cfg.seed + 7)
    prior_z = ctx.model.sample_prior(n, gen)
    brng = np.random.default_rng(cfg.seed + 2)

    def pair_mu(i, j):
        mu, _ = encode_array(ctx.model, np.concatenate([val_vox[pairs[i:j, 0]], val_vox[pairs[i:j, 1]]]), device, cfg.amp_dtype)
        return mu[: j - i], mu[j - i:]

    sets = {
        "real_test": lambda i, j: test_vox[test_idx[i:j]],
        "real_val": lambda i, j: val_vox[val_idx[i:j]],
        "prior": decoded(lambda i, j: prior_z[i:j]),
        "recon_test": decoded(lambda i, j: encode_array(ctx.model, test_vox[test_idx[i:j]], device, cfg.amp_dtype)[0]),
        "lerp_mid": decoded(lambda i, j: lerp(*pair_mu(i, j), 0.5)),
        "slerp_mid": decoded(lambda i, j: slerp(*pair_mu(i, j), 0.5)),
        "naive_mid": lambda i, j: np.stack([naive_blend(val_vox[a], val_vox[b], 0.5, brng) for a, b in pairs[i:j]]),
    }
    feats = {name: feats_of(fn, name) for name, fn in sets.items()}

    ref = feats["real_test"]
    out = {"n_chunks": int(n), "views": [list(v) for v in ctx.renderer.views], "images_per_set": int(len(ref)),
           "inception_weights": args.inception_weights, "k": 3, "vs_real_test": {}}
    for name, f in feats.items():
        if name == "real_test":
            continue
        pr = precision_recall(ref, f, k=3, device=device)
        out["vs_real_test"][name] = {"fid": frechet_distance(ref, f), **pr}
        r = out["vs_real_test"][name]
        print(f"  {name:11s} FID {r['fid']:8.2f}  precision {r['precision']:.3f}  recall {r['recall']:.3f}")
    out["note"] = "real_val is the floor: two disjoint sets of real chunks. Lower FID / higher P,R is better."

    show = {k: sets[k](0, min(6, n)) for k in ("real_test", "prior", "recon_test", "slerp_mid")}
    imgs = np.concatenate([ctx.render_one_view(v) for v in show.values()])
    titles = [f"{k} {i}" for k, v in show.items() for i in range(len(v))]
    image_grid(imgs, titles, min(6, n), ctx.out / "fid_renders.png", "What the FID network sees (view 1 of 4)")
    return out


# ------------------------------------------------------------------------------------------------ main
class Ctx:
    pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    add_checkpoint_args(ap)
    ap.add_argument("--tasks", default=",".join(TASKS), help=f"comma-separated subset of {TASKS}")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--recompute", action="store_true", help="re-encode latents even if eval/latents.npz exists")
    ap.add_argument("--probe-max-train", type=int, default=0, help="subsample train chunks for the probe (0 = all)")
    ap.add_argument("--n-pairs", type=int, default=200, help="interpolation pairs per group (cross-map, same-map)")
    ap.add_argument("--interp-steps", type=int, default=11)
    ap.add_argument("--prior-n", type=int, default=0, help="prior samples (0 = size of the test split)")
    ap.add_argument("--fid-n", type=int, default=5000, help="chunks per set (x 4 views = images)")
    ap.add_argument("--render-size", type=int, default=128)
    ap.add_argument("--render-batch", type=int, default=32)
    ap.add_argument("--inception-weights", default="imagenet", choices=["imagenet", "random"],
                    help="'random' is for offline smoke tests only")
    ap.add_argument("--max-chunks", type=int, default=None, help="smoke tests: cap val/test sizes")
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests: cap batches when encoding splits")
    ap.add_argument("--skip-done", action="store_true", help="skip tasks whose eval/<task>.json already exists")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    bad = set(tasks) - set(TASKS)
    if bad:
        raise SystemExit(f"unknown tasks {sorted(bad)}; choose from {TASKS}")

    ctx = Ctx()
    ctx.args = args
    ctx.cfg = cfg = load_config(args.config, args.set)
    ctx.device = device = get_device(args.allow_cpu)
    ctx.info = load_info(cfg.data_path)
    ctx.out = cfg.run_dir / "eval"
    ctx.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint or cfg.checkpoint_path
    ckpt = load_checkpoint(ckpt_path, device, args.trust_checkpoint)
    ctx.model = build_model(cfg, ctx.info["num_classes"]).to(device)
    ctx.model.load_state_dict(ckpt["model"])
    ctx.model.eval()
    ctx.weights = make_weights(ctx.info, cfg, device)
    if args.max_chunks:
        cfg.max_eval_batches = max(1, args.max_chunks // cfg.eval_batch_size)
    if any(t in tasks for t in ("interp", "prior", "fid")):
        ctx.val = load_split(cfg.data_path, "val", args.max_chunks)
        ctx.test = load_split(cfg.data_path, "test", args.max_chunks)
    from .render import VoxelRenderer
    ctx.renderer = VoxelRenderer(ctx.info["num_classes"], size=args.render_size, device=device)
    one_view = VoxelRenderer(ctx.info["num_classes"], size=args.render_size, views=[ctx.renderer.views[0]], device=device)
    ctx.render_one_view = lambda chunks: one_view(torch.as_tensor(np.ascontiguousarray(chunks))).cpu().numpy()

    print(f"evaluating {cfg.run_dir.name}: {ckpt_path} (epoch {ckpt.get('epoch')}, step {ckpt.get('step')}) -> {ctx.out}")
    summary_path = ctx.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for task in tasks:
        if args.skip_done and (ctx.out / f"{task}.json").exists():
            print(f"[{task}] already done, skipping")
            continue
        print(f"[{task}]")
        t0 = time.time()
        result = globals()[f"task_{task}"](ctx)
        result["seconds"] = round(time.time() - t0, 1)
        write_json(ctx.out / f"{task}.json", result)
        summary[task] = {"seconds": result["seconds"], "file": f"{task}.json"}
        write_json(summary_path, summary)
    print("done; results in", ctx.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
