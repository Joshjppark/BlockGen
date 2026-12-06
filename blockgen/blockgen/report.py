"""Collect every result into REPORT.md (all numbers as text) and results_bundle.tar.gz (report + figures + JSON).

    python -m blockgen.report

Safe to run at any time: missing pieces are listed as missing. The bundle leaves out checkpoints, latents and data.
"""
from __future__ import annotations

import json
import platform
import sys
import tarfile
import time
from pathlib import Path

from .config import ROOT
from .experiments import describe, load_experiments
from .prepare_data import MIDTERM_SPLITS, MIDTERM_TABLE1

RUNS = ROOT / "runs"
ORIGINAL = "midterm_original"


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "NO"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        return f"{x:.{nd}f}"
    return str(x)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(f(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows]
    return "\n".join(out)


def tail(path: Path, n=25):
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return "(log missing)"
    return "\n".join(lines[-n:])


def history_of(name):
    if name == ORIGINAL:
        mc = load(RUNS / ORIGINAL / "midterm" / "midterm_check.json") or {}
        return mc.get("history") or {}
    return load(RUNS / name / "history.json") or {}


def env_section():
    lines = [f"- generated {time.strftime('%F %T')} on {platform.node()} ({platform.platform()})",
             f"- python {sys.version.split()[0]}"]
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
        lines.append(f"- torch {torch.__version__}, CUDA {torch.version.cuda}, {gpu}")
    except ImportError:
        pass
    return "\n".join(lines)


def data_section():
    rep = load(ROOT / "data" / "processed" / "report.json")
    if not rep:
        return "Data report missing (data/processed/report.json): the data stage has not finished."
    rows = []
    for m, exp in MIDTERM_TABLE1.items():
        s = rep["map_stats"].get(m, {})
        got = (s.get("total"), s.get("solid"), s.get("dup"), s.get("kept"))
        rows.append([m, *[f"{g} / {e}" + ("" if g == e else " **≠**") for g, e in zip(got, exp)]])
    c = rep["consolidate"]
    splits = ", ".join(f"{k} {c['splits'].get(k)} (midterm {v})" for k, v in MIDTERM_SPLITS.items())
    return "\n".join([
        f"Revision `{rep['revision']}`; built in {rep.get('minutes')} min.\n",
        table(["map", "raw (got / midterm)", "too solid", "duplicates", "kept"], rows),
        f"\n- splits: {splits}",
        f"- block types in the data: {c['num_block_types']} (midterm text: 501); kept {c['kept_block_types']} "
        f"covering {100 * c['vocab_coverage']:.3f}% of blocks",
        f"- per-map split counts: `{json.dumps(c['split_per_map'])}`",
    ])


def original_section():
    mc = load(RUNS / ORIGINAL / "midterm" / "midterm_check.json")
    if not mc:
        return "Not run yet (runs/midterm_original/midterm/midterm_check.json missing)."
    rows = [[r["check"], "yes" if r["ok"] else "**NO**", json.dumps(r["got"]), json.dumps(r["midterm"]), r["note"]]
            for r in mc["checks"]]
    out = [f"Checkpoint `{mc.get('checkpoint')}`. **Verdict: {mc['verdict']}**\n",
           table(["check", "ok", "got", "midterm / logged", "note"], rows),
           "\nValidation metrics recomputed now: `" + json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                                                 for k, v in mc["val_metrics_now"].items()}) + "`",
           f"\nPCA explained variance, top 10 (%): {[round(x, 2) for x in mc['pca_explained_top10']]}",
           "\nFigures: `runs/midterm_original/midterm/fig1_training.png`, `fig2_pca.png`, `fig3_reconstructions.png`, "
           "`fig4_interp_prior.png` (compare with midterm Figures 1-4)."]
    return "\n".join(out)


def val_history_table(hist):
    val = hist.get("val") or []
    if not val:
        return "(no validation history)"
    keys = [k for k in ("recon", "nll", "kl", "loss", "acc", "solid_acc", "occ_iou", "occ_iou_chunk", "pred_fill",
                        "active_units") if k in val[0]]
    rows = [[v.get("epoch"), v.get("step")] + [v.get(k) for k in keys] for v in val]
    train = hist.get("train") or []
    extra = ""
    if train:
        peak = max(train, key=lambda h: h["kl"])
        extra = (f"\n\nTrain log: {len(train)} entries; first recon {f(train[0]['recon'])}, last recon "
                 f"{f(train[-1]['recon'])}; KL peak {f(peak['kl'])} at step {peak['step']}; last KL {f(train[-1]['kl'])}.")
    return table(["epoch", "step"] + keys, rows) + extra


def run_names():
    names = [ORIGINAL] if (RUNS / ORIGINAL).exists() else []
    try:
        names += list(load_experiments())
    except (OSError, json.JSONDecodeError):
        pass
    return names


def get_eval(name, task):
    return load(RUNS / name / "eval" / f"{task}.json")


def comparison_section(names, why, status):
    rows = []
    for n in names:
        hist = history_of(n)
        val = (hist.get("val") or [{}])[-1]
        rec = get_eval(n, "recon") or {}
        v = rec.get("val", {}) or val
        t = rec.get("test", {})
        probe = (get_eval(n, "probe") or {}).get("probes", {})
        prior = get_eval(n, "prior") or {}
        fid = (get_eval(n, "fid") or {}).get("vs_real_test", {})
        st = "evaluated" if n == ORIGINAL else (status.get(n, {}).get("state", "not started"))
        rows.append([
            n, st, val.get("epoch", "–") if isinstance(val.get("epoch"), int) else "–",
            v.get("nll"), v.get("neg_elbo"), v.get("kl"), v.get("acc"), v.get("solid_acc"), v.get("occ_iou"),
            v.get("active_units"), t.get("nll"),
            probe.get("latent_mu", {}).get("test", {}).get("balanced_accuracy"),
            prior.get("generated", {}).get("floating"), prior.get("distances", {}).get("fake_fill"),
            fid.get("prior", {}).get("fid"), fid.get("prior", {}).get("precision"), fid.get("prior", {}).get("recall"),
            fid.get("recon_test", {}).get("fid"), fid.get("slerp_mid", {}).get("fid"),
        ])
    head = ["run", "status", "last epoch", "val nll", "val -ELBO", "val KL", "acc", "non-air acc", "occ IoU",
            "active", "test nll", "probe bal. acc (test)", "prior floating", "prior fill", "FID prior", "P prior",
            "R prior", "FID recon", "FID slerp mid"]
    ref = []
    for n in names:
        pr = get_eval(n, "prior")
        if pr:
            ref.append(f"real test chunks: fill {f(pr['distances']['real_fill'])}, floating {f(pr['real']['floating'], 4)}")
            break
    for n in names:
        fd = (get_eval(n, "fid") or {}).get("vs_real_test", {})
        if "real_val" in fd:
            ref.append(f"FID floor (real val vs real test): {f(fd['real_val']['fid'])}, P {f(fd['real_val']['precision'])}, "
                       f"R {f(fd['real_val']['recall'])}; naive voxel blend midpoints: FID {f(fd.get('naive_mid', {}).get('fid'))}")
            break
    whys = "\n".join(f"- **{n}**: {why.get(n, 'the midterm model (vae_last.pt)' if n == ORIGINAL else '')}" for n in names)
    return "\n".join([
        "nll / -ELBO / KL are nats per chunk and comparable across runs (the weighted `recon` is not). acc = all voxels; "
        "non-air acc = voxels holding a block; floating = share of blocks in pieces touching no chunk face "
        "(lower is better, compare with real chunks); FID/P/R: rendered chunks vs rendered test chunks.\n",
        table(head, rows), "", "Reference: " + "; ".join(ref) if ref else "", "", whys])


def interp_section(names):
    rows = []
    for n in names:
        it = get_eval(n, "interp")
        if not it:
            continue
        for g in ("cross_map", "same_map"):
            for m in ("lerp", "slerp", "naive"):
                r = it["groups"].get(g, {}).get("methods", {}).get(m)
                if not r:
                    continue
                im = r["interior_mean"]
                rows.append([n, g, m, im.get("fill"), im.get("floating_frac"), im.get("ungrounded_frac"),
                             im.get("components"), im.get("largest_frac"), r.get("abruptness_mean"),
                             r.get("total_change_mean"), im.get("z_norm")])
    if not rows:
        return "No interpolation results yet."
    norms = []
    for n in names:
        it = get_eval(n, "interp")
        if it:
            norms.append(f"{n}: mean ||mu|| {f(it['val_mu_norm_mean'], 2)} ± {f(it['val_mu_norm_std'], 2)} (sqrt(d) = {f(it['sqrt_d'], 2)})")
    return "\n".join([
        "Means over interior steps 0 < t < 1 and over pairs. abruptness = largest single-step change / total change "
        "(1/(T-1) = perfectly gradual, 1 = one jump).\n",
        table(["run", "pairs", "method", "fill", "floating", "ungrounded", "pieces", "largest piece", "abruptness",
               "total change", "‖z‖"], rows),
        "\nLatent norms: " + "; ".join(norms)])


def probe_section(names):
    rows = []
    for n in names:
        pr = get_eval(n, "probe")
        if not pr:
            continue
        for feat, res in pr["probes"].items():
            rows.append([n, feat, res["val"]["balanced_accuracy"], res["test"]["balanced_accuracy"],
                         ", ".join(f"{k} {v:.2f}" for k, v in res["test"]["per_map_recall"].items())])
    if not rows:
        return "No probe results yet."
    return ("Chance = 0.167. `block_histogram` is the control: a probe on per-chunk block-type counts.\n\n"
            + table(["run", "features", "val bal. acc", "test bal. acc", "test recall per map"], rows))


def fid_section(names):
    rows = []
    for n in names:
        fd = get_eval(n, "fid")
        if not fd:
            continue
        for s, r in fd["vs_real_test"].items():
            rows.append([n, s, r["fid"], r["precision"], r["recall"]])
    if not rows:
        return "No FID results yet."
    return table(["run", "set vs real test", "FID", "precision", "recall"], rows)


def recon_section(names):
    rows = []
    for n in names:
        rec = get_eval(n, "recon")
        if not rec:
            continue
        for split in ("val", "test"):
            r = rec[split]
            rows.append([n, split, r.get("recon"), r.get("nll"), r.get("kl"), r.get("acc"), r.get("solid_acc"),
                         r.get("occ_iou"), r.get("true_fill"), r.get("pred_fill"), r.get("active_units")])
    if not rows:
        return "No reconstruction results yet."
    return table(["run", "split", "weighted recon", "nll", "KL", "acc", "non-air acc", "occ IoU", "true fill",
                  "predicted fill", "active"], rows)


def prior_section(names):
    rows = []
    for n in names:
        p = get_eval(n, "prior")
        if not p:
            continue
        g, d = p["generated"], p["distances"]
        rows.append([n, d["fake_fill"], d["fill_distance"], d["block_distance"], g["floating"], g["ungrounded"],
                     g["mean_components"], g["empty_chunks"]])
        real = p["real"]
    if not rows:
        return "No prior-sample results yet."
    rows.append(["(real test chunks)", real["mean_fill"], 0.0, 0.0, real["floating"], real["ungrounded"],
                 real["mean_components"], real["empty_chunks"]])
    return table(["run", "fill", "fill W-dist", "block TV dist", "floating", "ungrounded", "pieces", "empty chunks"], rows)


def figures_section(names):
    lines = []
    for n in names:
        figs = sorted(p.relative_to(ROOT).as_posix() for p in (RUNS / n).glob("*/*.png"))
        if figs:
            lines.append(f"- **{n}**: " + ", ".join(f"`{p}`" for p in figs))
    return "\n".join(lines) or "No figures yet."


def failures_section(status):
    out = []
    for n, s in status.items():
        if str(s.get("state", "")).startswith("FAILED"):
            out.append(f"### {n}: {s['state']}\n```\n{tail(ROOT / s['log'])}\n```")
    for stage in ("prepare_data", "reproduce_midterm", "evaluate_original", "experiments"):
        log = ROOT / "logs" / f"{stage}.log"
        if log.exists() and any(w in log.read_text(errors="replace") for w in ("Traceback", "Error", "error:")):
            out.append(f"### logs/{stage}.log contains an error (last lines)\n```\n{tail(log)}\n```")
    return "\n\n".join(out) or "None."


def main() -> int:
    status = load(RUNS / "experiments_status.json") or {}
    try:
        why = describe()
    except (OSError, json.JSONDecodeError):
        why = {}
    names = run_names()
    sections = [
        ("Environment", env_section()),
        ("1. Data (rebuilt) vs the midterm", data_section()),
        ("2. Midterm checkpoint `vae_last.pt` vs the midterm report", original_section()),
        ("3. All runs at a glance", comparison_section(names, why, status)),
        ("4. Reconstruction (val and test)", recon_section(names)),
        ("5. Linear probe on mu (source map)", probe_section(names)),
        ("6. Interpolation: lerp vs slerp vs naive voxel blend", interp_section(names)),
        ("7. Prior samples vs real test chunks", prior_section(names)),
        ("8. Render-based FID / precision / recall", fid_section(names)),
        ("9. Per-epoch validation history", "\n\n".join(f"### {n}\n\n{val_history_table(history_of(n))}" for n in names)),
        ("10. Failures", failures_section(status)),
        ("11. Figures (in results_bundle.tar.gz)", figures_section(names)),
    ]
    md = "# BlockGen results\n\n" + "\n\n".join(f"## {t}\n\n{body}" for t, body in sections) + "\n"
    (ROOT / "REPORT.md").write_text(md)

    bundle = ROOT / "results_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tar:
        tar.add(ROOT / "REPORT.md", arcname="REPORT.md")
        patterns = ["runs/*/midterm/*.png", "runs/*/midterm/*.json", "runs/*/eval/*.png", "runs/*/eval/*.json",
                    "runs/*/history.json", "runs/*/config.json", "runs/experiments_status.json",
                    "data/processed/report.json", "data/processed/vocab.json", "logs/*.log"]
        for pat in patterns:
            for p in sorted(ROOT.glob(pat)):
                tar.add(p, arcname=p.relative_to(ROOT).as_posix())
    print(f"wrote {ROOT / 'REPORT.md'} and {bundle} ({bundle.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
