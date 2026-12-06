"""Step 3 check: redraw midterm Figures 1-4 from a trained run and compare its numbers with the midterm report.

    python -m blockgen.reproduce_midterm --config configs/midterm_original.json   # the midterm weights (vae_last.pt)
    python -m blockgen.reproduce_midterm                                           # a retrained runs/baseline

Writes runs/<name>/midterm/{fig1_training,fig2_pca,fig3_reconstructions,fig4_interp_prior}.png and
midterm_check.json, and prints a table. Three kinds of checks:

- data (Table 1, split sizes, class weights): must match exactly;
- recomputed vs logged: the checkpoint stores the validation metrics logged when it was saved. They are
  recomputed now with this code on the rebuilt data, which tests the data, the vocabulary, the model code and
  the restored metric definitions in one go. They should agree to within fp16 noise;
- training curve vs the report: from the stored history. Exact for the midterm weights; a retrained model can
  only match within tolerances (different seed stream, non-deterministic GPU kernels).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from .config import add_checkpoint_args, add_config_args, load_config
from .data import load_info
from .losses import class_weights, make_weights
from .metrics import decode_ids, encode_array, evaluate_recon
from .model import build_model, num_params
from .prepare_data import MIDTERM_NUM_BLOCK_TYPES, MIDTERM_SPLITS, MIDTERM_TABLE1
from .utils import get_device, load_checkpoint, to_jsonable, write_json
from .viz import plt, scatter_by_label, show_chunk

# Numbers from the midterm report (and the training log saved in train_vae.ipynb, in brackets in the notes).
MIDTERM = {
    "params_M": 7.10,
    "total_steps": 53400,
    "air_fraction": 0.717,
    "weight_air": 0.27,
    "weight_max": 22.7,
    "val_recon_first": 86066.3,
    "val_recon_last": 53839.1,
    "val_kl_last": 498.7,
    "train_kl_peak": 1800.0,
    "solid_acc_first": 0.5266,
    "solid_acc_last": 0.6348,
    "acc_last": 0.7338,
    "occ_iou_range": (0.5574, 0.5942),
    "pca_pc1": 10.2,
    "pca_pc2": 7.3,
}


def first_example_per_map(model_cfg, n_maps):
    from .data import iterate_batches
    examples = {}
    for x, y in iterate_batches(model_cfg.data_path, "val", 512, shuffle=False, mix=model_cfg.mix):
        for i in range(len(y)):
            examples.setdefault(int(y[i]), x[i])
        if len(examples) == n_maps:
            break
    return torch.stack([examples[i] for i in range(n_maps)]).numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    add_checkpoint_args(ap)
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = get_device(args.allow_cpu)
    info = load_info(cfg.data_path)
    names = info["label_names"]
    out = cfg.run_dir / "midterm"
    out.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.checkpoint or cfg.checkpoint_path
    ckpt = load_checkpoint(ckpt_path, device, args.trust_checkpoint)
    print(f"checkpoint: {ckpt_path} (epoch {ckpt.get('epoch')}, step {ckpt.get('step')})")
    model = build_model(cfg, info["num_classes"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    history = ckpt.get("history")
    if not history and (cfg.run_dir / "history.json").exists():
        history = json.loads((cfg.run_dir / "history.json").read_text())
    history = history or {"train": [], "val": []}
    train_h, val_h = history["train"], history["val"]

    rows = []

    def check(name, got, expected, ok, note=""):
        rows.append({"check": name, "got": to_jsonable(got), "midterm": to_jsonable(expected), "ok": bool(ok),
                     "note": note})

    # ---------------------------------------------------------------- data (must match exactly)
    report_path = cfg.data_path / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        for m, (raw, solid, dup, kept) in MIDTERM_TABLE1.items():
            s = report["map_stats"].get(m, {})
            got = [s.get("total"), s.get("solid"), s.get("dup"), s.get("kept")]
            check(f"Table 1 {m} (raw, solid, dup, kept)", got, [raw, solid, dup, kept], got == [raw, solid, dup, kept])
        check("block types in the data", report["consolidate"]["num_block_types"], MIDTERM_NUM_BLOCK_TYPES,
              report["consolidate"]["num_block_types"] == MIDTERM_NUM_BLOCK_TYPES)
    else:
        check("data report", "missing", "data/processed/report.json", False, "run prepare_data")
    check("split sizes", info["splits"], MIDTERM_SPLITS, info["splits"] == MIDTERM_SPLITS)

    counts = np.array(info["block_counts"], float)
    air = counts[0] / counts.sum()
    w = class_weights(info["block_counts"], cfg.class_weight_power, cfg.class_weight_eps)
    check("air fraction", round(air, 4), MIDTERM["air_fraction"], abs(air - MIDTERM["air_fraction"]) < 0.0015)
    check("class weight air / max", [round(w[0].item(), 2), round(w.max().item(), 2)],
          [MIDTERM["weight_air"], MIDTERM["weight_max"]],
          abs(w[0].item() - MIDTERM["weight_air"]) < 0.01 and abs(w.max().item() - MIDTERM["weight_max"]) < 0.1)
    p = num_params(model) / 1e6
    check("parameters (M)", round(p, 2), MIDTERM["params_M"], round(p, 2) == MIDTERM["params_M"])

    # ---------------------------------------------------------------- training (statistical match)
    steps = val_h[-1]["step"] if val_h else None
    check("total steps", steps, MIDTERM["total_steps"], steps == MIDTERM["total_steps"], "10 epochs x 5,340 steps")
    if val_h:
        r0, r1 = val_h[0]["recon"], val_h[-1]["recon"]
        check("val recon after epoch 0", round(r0), MIDTERM["val_recon_first"], abs(r0 / MIDTERM["val_recon_first"] - 1) < 0.10, "+-10%")
        check("val recon after last epoch", round(r1), MIDTERM["val_recon_last"], abs(r1 / MIDTERM["val_recon_last"] - 1) < 0.08, "+-8%")
        drop = 100 * (1 - r1 / r0)
        check("val recon drop (%)", round(drop, 1), 37, abs(drop - 37) < 6, "+-6 points")
        kl1 = val_h[-1]["kl"]
        check("val KL after last epoch", round(kl1), MIDTERM["val_kl_last"], 400 <= kl1 <= 600, "report: settles at 450-500")
        au = [v["active_units"] for v in val_h]
        check("active units, every epoch", sorted(set(au)), [256], set(au) == {256})
        if "solid_acc" in val_h[0]:
            s0, s1 = val_h[0]["solid_acc"], val_h[-1]["solid_acc"]
            check("non-air accuracy epoch 0", round(s0, 3), MIDTERM["solid_acc_first"], abs(s0 - MIDTERM["solid_acc_first"]) < 0.05, "+-0.05")
            check("non-air accuracy last epoch", round(s1, 3), MIDTERM["solid_acc_last"], abs(s1 - MIDTERM["solid_acc_last"]) < 0.03, "+-0.03")
        if "acc" in val_h[-1]:
            a1 = val_h[-1]["acc"]
            check("voxel accuracy last epoch", round(a1, 3), MIDTERM["acc_last"], abs(a1 - MIDTERM["acc_last"]) < 0.03, "+-0.03")
        if "occ_iou" in val_h[0]:
            ious = [v["occ_iou"] for v in val_h]
            check("occupancy IoU range over epochs", [round(min(ious), 3), round(max(ious), 3)], list(MIDTERM["occ_iou_range"]),
                  min(ious) > 0.52 and max(ious) < 0.63, "0.52-0.63; IoU definition reconstructed (pooled)")
    if train_h:
        peak = max(h["kl"] for h in train_h)
        check("train KL peak", round(peak), MIDTERM["train_kl_peak"], 1200 <= peak <= 2500, "report: 'near 1,800'")

    # ---------------------------------------------------------------- val metrics now + PCA (Figure 2)
    weights = make_weights(info, cfg, device)
    val_metrics, val_mu, val_labels = evaluate_recon(model, cfg, "val", weights, device)

    # ---------------------------------------------------------------- recomputed now vs logged in the checkpoint
    # Same weights, same data, same metric code => should agree up to fp16 / kernel noise. A mismatch means the
    # rebuilt data or vocabulary differs from the run that produced the checkpoint, or a metric definition differs.
    logged = val_h[-1] if val_h else {}
    for key, rel in (("recon", 0.005), ("kl", 0.01), ("loss", 0.005)):
        if key in logged:
            got, exp = val_metrics[key], logged[key]
            check(f"recomputed val {key} vs logged", round(got, 1), round(exp, 1), abs(got / exp - 1) < rel,
                  f"rel. tol {rel:.1%}")
    for key in ("acc", "solid_acc"):
        if key in logged:
            got, exp = val_metrics[key], logged[key]
            check(f"recomputed val {key} vs logged", round(got, 4), round(exp, 4), abs(got - exp) < 0.003, "abs. tol 0.003")
    if "occ_iou" in logged:
        pooled, per_chunk, exp = val_metrics["occ_iou"], val_metrics["occ_iou_chunk"], logged["occ_iou"]
        which = "pooled" if abs(pooled - exp) <= abs(per_chunk - exp) else "per-chunk mean"
        check("recomputed val occ_iou vs logged (pooled, per-chunk)", [round(pooled, 4), round(per_chunk, 4)],
              round(exp, 4), min(abs(pooled - exp), abs(per_chunk - exp)) < 0.003,
              f"closer definition: {which}")
    if "active_units" in logged:
        check("recomputed active units vs logged", val_metrics["active_units"], logged["active_units"],
              val_metrics["active_units"] == logged["active_units"])

    centered = val_mu - val_mu.mean(0)
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    explained = (100 * sv ** 2 / (sv ** 2).sum()).astype(float)
    check("PCA PC1 / PC2 variance (%)", [round(explained[0], 1), round(explained[1], 1)], [MIDTERM["pca_pc1"], MIDTERM["pca_pc2"]],
          abs(explained[0] + explained[1] - 17.5) < 4, "sum within +-4 points of 17.5")
    proj = centered @ vt[:2].T
    scatter_by_label(proj, val_labels, names, out / "fig2_pca.png", "PCA of Latent Means (Validation Set)",
                     f"PC1 ({explained[0]:.1f}% of variance)", f"PC2 ({explained[1]:.1f}% of variance)")

    # ---------------------------------------------------------------- Figure 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    axes[0].plot([h["step"] for h in train_h], [h["recon"] for h in train_h], label="train")
    axes[0].plot([h["step"] for h in val_h], [h["recon"] for h in val_h], "o-", label="val")
    axes[0].set(title="weighted reconstruction loss per chunk", xlabel="step", yscale="log")
    axes[0].legend()
    axes[1].plot([h["step"] for h in train_h], [h["kl"] for h in train_h], label="KL")
    axes[1].plot([h["step"] for h in train_h], [h["beta"] * 100 for h in train_h], label="beta x 100")
    axes[1].set(title="KL divergence per chunk (nats)", xlabel="step")
    axes[1].legend()
    for key in ("solid_acc", "occ_iou", "acc"):
        if val_h and key in val_h[0]:
            axes[2].plot([h["epoch"] for h in val_h], [h[key] for h in val_h], "o-", label=key)
    axes[2].set(title="validation accuracies", xlabel="epoch", ylim=(0, 1))
    axes[2].legend()
    plt.tight_layout()
    fig.savefig(out / "fig1_training.png", dpi=130)
    plt.close(fig)

    # ---------------------------------------------------------------- Figure 3: first val chunk of each map
    examples = first_example_per_map(cfg, len(names))
    ex_mu, _ = encode_array(model, examples, device, cfg.amp_dtype)
    recon = decode_ids(model, ex_mu, device, cfg.amp_dtype)
    fig = plt.figure(figsize=(3 * len(names), 6))
    for i, m in enumerate(names):
        show_chunk(fig.add_subplot(2, len(names), i + 1, projection="3d"), examples[i], f"{m}\noriginal")
        show_chunk(fig.add_subplot(2, len(names), len(names) + i + 1, projection="3d"), recon[i], "reconstruction")
    plt.tight_layout()
    fig.savefig(out / "fig3_reconstructions.png", dpi=110)
    plt.close(fig)

    # ---------------------------------------------------------------- Figure 4: lerp first -> last map, prior samples
    alphas = np.linspace(0, 1, 6)
    a, b = ex_mu[0], ex_mu[len(names) - 1]
    interp = decode_ids(model, torch.stack([(1 - t) * a + t * b for t in alphas]), device, cfg.amp_dtype)
    gen = torch.Generator().manual_seed(cfg.seed)
    prior = decode_ids(model, model.sample_prior(6, gen), device, cfg.amp_dtype)
    fig = plt.figure(figsize=(18, 6))
    for i, t in enumerate(alphas):
        show_chunk(fig.add_subplot(2, 6, i + 1, projection="3d"), interp[i], f"{names[0]} -> {names[-1]}\nt={t:.1f}")
        show_chunk(fig.add_subplot(2, 6, 6 + i + 1, projection="3d"), prior[i], f"prior sample {i}")
    plt.tight_layout()
    fig.savefig(out / "fig4_interp_prior.png", dpi=110)
    plt.close(fig)

    # ---------------------------------------------------------------- report
    n_ok = sum(r["ok"] for r in rows)
    print(f"\n{'check':45s} {'ok':4s} {'got':>28s}   midterm")
    for r in rows:
        print(f"{r['check']:45s} {'yes' if r['ok'] else 'NO':4s} {json.dumps(r['got']):>28s}   "
              f"{json.dumps(r['midterm'])}  {r['note']}")
    verdict = "REPLICATED" if n_ok == len(rows) else f"{len(rows) - n_ok} CHECK(S) OFF"
    print(f"\n{n_ok}/{len(rows)} checks pass -> {verdict}. Also compare the figures in {out} with Figures 1-4 by eye.")
    write_json(out / "midterm_check.json", {"checkpoint": str(ckpt_path), "checks": rows, "val_metrics_now": val_metrics,
                                            "pca_explained_top10": explained[:10], "verdict": verdict,
                                            "history": history})
    return 0 if n_ok == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
