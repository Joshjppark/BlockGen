"""Plotting helpers (headless)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MAP_COLORS = plt.cm.tab10.colors


def show_chunk(ax, chunk, title="", up_axis=1):
    """Matplotlib voxels with the vertical axis up; colour = block id mod 20, as in the midterm figures."""
    upright = np.moveaxis(np.asarray(chunk), up_axis, -1)
    ax.voxels(upright != 0, facecolors=plt.cm.tab20(upright % 20), edgecolor=None)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()


def voxel_grid(chunks, titles, ncols, path, suptitle=None, cell=3.0):
    nrows = int(np.ceil(len(chunks) / ncols))
    fig = plt.figure(figsize=(cell * ncols, cell * nrows))
    for i, (c, t) in enumerate(zip(chunks, titles)):
        show_chunk(fig.add_subplot(nrows, ncols, i + 1, projection="3d"), c, t)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def image_grid(images, titles, ncols, path, suptitle=None, cell=2.2):
    """images: [N,3,H,W] float in [0,1] (e.g. from render.VoxelRenderer)."""
    images = np.asarray(images)
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * nrows + 0.3), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, img, t in zip(axes.ravel(), images, titles):
        ax.imshow(np.clip(img.transpose(1, 2, 0), 0, 1))
        ax.set_title(t, fontsize=7)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def scatter_by_label(points, labels, names, path, title, xlabel, ylabel):
    fig = plt.figure(figsize=(6.5, 5.5))
    for i, name in enumerate(names):
        m = labels == i
        plt.scatter(points[m, 0], points[m, 1], s=2, alpha=0.4, label=name, color=MAP_COLORS[i % 10])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(title="Source map", markerscale=5, fontsize=7, title_fontsize=8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
