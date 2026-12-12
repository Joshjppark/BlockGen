"""Redraws the midterm figures (reconstructions, interpolation, prior samples) with the renderer of the FID evaluation.

    python make_midterm_figure.py /path/to/vae_last.pt /path/to/data/processed

Uses the same chunks as the midterm report (the first validation chunk of each map) and the same seed for the
prior samples as blockgen.reproduce_midterm. Writes figures/midterm_renders.png next to this script.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blockgen"))
from blockgen.config import Config  # noqa: E402
from blockgen.data import load_info  # noqa: E402
from blockgen.metrics import decode_ids, encode_array  # noqa: E402
from blockgen.model import build_model  # noqa: E402
from blockgen.render import VoxelRenderer  # noqa: E402
from blockgen.reproduce_midterm import first_example_per_map  # noqa: E402
from blockgen.utils import load_checkpoint  # noqa: E402

checkpoint_path, data_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "font.family": "serif"})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = Config(name="midterm_original", data_dir=str(data_dir))
info = load_info(data_dir)
model = build_model(config, info["num_classes"]).to(device)
model.load_state_dict(load_checkpoint(checkpoint_path, device)["model"])
model.eval()

examples = first_example_per_map(config, len(info["label_names"]))
latent_means, _ = encode_array(model, examples, device, config.amp_dtype)
reconstructions = decode_ids(model, latent_means, device, config.amp_dtype)

steps = np.linspace(0, 1, 6)
start, end = latent_means[0], latent_means[-1]
interpolation = decode_ids(model, torch.stack([(1 - t) * start + t * end for t in steps]), device, config.amp_dtype)

generator = torch.Generator().manual_seed(config.seed)
prior_samples = decode_ids(model, model.sample_prior(6, generator), device, config.amp_dtype)

renderer = VoxelRenderer(info["num_classes"], size=192, views=((45, 30),), device=device)


def render(chunks):
    images = renderer(torch.from_numpy(np.asarray(chunks)))
    return images.permute(0, 2, 3, 1).cpu().numpy()


rows = [render(examples), render(reconstructions), render(interpolation), render(prior_samples)]
row_labels = ["validation\nchunk", "reconstruction", "linear\ninterpolation", "prior\nsample"]
map_titles = [name.replace("_", "_\n", 1) for name in info["label_names"]]

figure, axes = plt.subplots(len(rows), 6, figsize=(6 * 0.5, len(rows) * 0.5),
                            gridspec_kw={"wspace": 0.03, "hspace": 0.03})
figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
for row_index, (row, label) in enumerate(zip(rows, row_labels)):
    for column, image in enumerate(row):
        axis = axes[row_index, column]
        axis.imshow(image)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        if column == 0:
            axis.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=4)
        if row_index == 0:
            axis.set_title(map_titles[column], pad=2)
figure.savefig(out_dir / "midterm_renders.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
print("wrote", out_dir / "midterm_renders.png")
