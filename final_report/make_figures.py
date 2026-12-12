"""Builds the final-report figures from an unpacked results_bundle.tar.gz.

    python make_figures.py /path/to/unpacked/bundle

Writes figures/*.pdf / *.png next to this script. Needs numpy, matplotlib and Pillow.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BUNDLE = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif"})

# Panel geometry of the evaluation figures written by blockgen.evaluate (6 columns of square renders).
FID_COLS, FID_ROWS, FID_SIZE = [25, 286, 547, 808, 1069, 1330], {"real_test": 69, "prior": 328,
                                                                   "recon_test": 587, "slerp_mid": 845}, 229
INTERP_COLS, INTERP_ROW0, INTERP_PITCH, INTERP_SIZE = [27, 288, 549, 810, 1071, 1332], 73, 262, 225


def panels(path, top, cols, size):
    im = np.asarray(Image.open(path).convert("RGB"))
    return [im[top:top + size, c:c + size] for c in cols]


def grid(rows, labels, path, col_titles=None, scale=1.05, dpi=220):
    n_rows, n_cols = len(rows), len(rows[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(scale * n_cols, scale * n_rows),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for r, (row, label) in enumerate(zip(rows, labels)):
        for c, img in enumerate(row):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=4)
            if r == 0 and col_titles:
                ax.set_title(col_titles[c], pad=2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, dpi=dpi)
    plt.close(fig)


def fid_row(run, row, n=6):
    return panels(BUNDLE / f"runs/{run}/eval/fid_renders.png", FID_ROWS[row], FID_COLS[:n], FID_SIZE)


# Figure: validation NLL and occupancy IoU per epoch for every run.
RUNS = {
    "baseline": ("baseline", "k", "-"),
    "no_class_weights": ("no class weights", "tab:red", "-"),
    "no_kl_warmup": ("no KL warm-up", "tab:orange", "--"),
    "no_free_bits": ("no free bits", "tab:olive", ":"),
    "air_weight_0.25": (r"$w \propto p^{-1/4}$", "tab:blue", "-"),
    "air_weight_0.25_30ep": (r"$w \propto p^{-1/4}$, 30 ep.", "tab:blue", "--"),
    "latent_grid_4": ("latent grid", "tab:green", "-"),
    "vampprior": ("VampPrior", "tab:brown", "-"),
}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
for run, (label, color, ls) in RUNS.items():
    val = json.loads((BUNDLE / f"runs/{run}/history.json").read_text())["val"]
    ep = [v["epoch"] + 1 for v in val]
    axes[0].plot(ep, [v["nll"] / 1e3 for v in val], color=color, ls=ls, lw=1.1, label=label)
    axes[1].plot(ep, [v["occ_iou"] for v in val], color=color, ls=ls, lw=1.1)
axes[0].set(xlabel="epoch", ylabel="val NLL (k nats / chunk)", yscale="log")
axes[0].set_yticks([15, 20, 30, 40])
axes[0].set_yticklabels(["15", "20", "30", "40"])
axes[0].minorticks_off()
axes[1].set(xlabel="epoch", ylabel="val occupancy IoU")
for ax in axes:
    ax.grid(alpha=0.3, lw=0.5)
fig.legend(loc="center left", bbox_to_anchor=(0.99, 0.5), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "curves.pdf", bbox_inches="tight")
plt.close(fig)

# Figure: reconstructions (encode to mu, decode) of the same test chunks by the baseline and one model each from
# Experiments 1, 2 and 3. The row labels name the experiment, as in the report.
RECON_ROWS = [("baseline", "real_test", "test chunk\n(input)"),
              ("baseline", "recon_test", "baseline"),
              ("no_class_weights", "recon_test", "Exp. 1:\nno class\nweights"),
              ("air_weight_0.25_30ep", "recon_test", "Exp. 2:\n$\\alpha = 1/4$,\n30 epochs"),
              ("latent_grid_4", "recon_test", "Exp. 3:\nlatent grid")]
grid([fid_row(run, row) for run, row, _ in RECON_ROWS], [label for _, _, label in RECON_ROWS], OUT / "recon.png")

# Figures: prior samples and interpolation, drawn at their printed size since they sit side by side.
grid([fid_row("baseline", "prior"), fid_row("latent_grid_4", "prior"), fid_row("vampprior", "prior")],
     ["baseline\n$\\mathcal{N}(0, I)$", "latent grid\n$\\mathcal{N}(0, I)$", "VampPrior"], OUT / "prior.png",
     scale=0.37, dpi=600)

# Figure: one cross-map interpolation (second pair of the baseline figure), lerp / slerp / naive blend.
path = BUNDLE / "runs/baseline/eval/interp_examples.png"
rows = [panels(path, INTERP_ROW0 + (3 + k) * INTERP_PITCH, INTERP_COLS, INTERP_SIZE) for k in range(3)]
grid(rows, ["lerp", "slerp", "naive\nblend"], OUT / "interp.png",
     col_titles=["$t=0$", "0.2", "0.4", "0.6", "0.8", "1"], scale=0.37, dpi=600)

# UMAP of the midterm model's latent means (copied as is).
Image.open(BUNDLE / "runs/midterm_original/eval/umap.png").save(OUT / "umap.png")
print("wrote", sorted(p.name for p in OUT.iterdir()))
