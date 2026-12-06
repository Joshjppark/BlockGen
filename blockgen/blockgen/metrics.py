"""Reconstruction metrics, encoding/decoding helpers and structural checks (floating blocks, components).

``evaluate_recon`` restores the metrics that the midterm training log printed (loss, kl, acc, occ_iou) but that
the final version of train_vae.ipynb no longer computed.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage
from scipy.stats import wasserstein_distance

from .data import iterate_batches
from .losses import nll_per_chunk, vae_objective
from .utils import autocast


@torch.no_grad()
def evaluate_recon(model, cfg, split, weights, device, max_batches=None):
    """Metrics on one split, each averaged per chunk or per voxel. Returns (metrics, mu [N,d], labels [N]).

    - recon, kl, loss: weighted reconstruction, raw KL, and recon + max_beta * free-bits KL (as in the log)
    - nll, neg_elbo: unweighted -log p(x|z) and nll + kl, in nats per chunk: comparable across all variants
      (recon is not, because its weighting depends on the variant)
    - acc: voxel accuracy over all voxels (predicting air everywhere scores the air fraction, ~0.72)
    - solid_acc: accuracy over voxels that hold a block in the real chunk ("non-air accuracy")
    - occ_iou: IoU of the filled voxels, pooled over the split (intersection sum / union sum)
    - occ_iou_chunk: the same IoU averaged per chunk (the midterm log does not say which of the two it used)
    - active_units: latent dims with Var_x(mu_j(x)) > 0.01
    """
    model.eval()
    max_batches = max_batches if max_batches is not None else cfg.max_eval_batches
    tot = {k: torch.zeros((), dtype=torch.float64, device=device)
           for k in ("loss", "recon", "kl", "nll", "correct", "solid_correct", "solid", "inter", "union",
                     "iou_chunk", "pred_solid")}
    n_chunks, n_voxels = 0, 0
    mus, labels = [], []
    for x, y in iterate_batches(cfg.data_path, split, cfg.eval_batch_size, shuffle=False, mix=cfg.mix,
                                max_batches=max_batches):
        x = x.to(device, non_blocking=True).long()
        with autocast(device, cfg.amp_dtype):
            out, mu, log_var, z = model(x)
        loss, recon, kl = vae_objective(model, out, x, mu, log_var, z, cfg.max_beta, cfg.free_bits, weights)
        tot["nll"] += nll_per_chunk(model, out, x).double() * x.shape[0]
        pred = model.predict(out)
        b = x.shape[0]
        solid, pred_solid = x != 0, pred != 0
        hit = pred == x
        inter = (solid & pred_solid).flatten(1).sum(1).double()
        union = (solid | pred_solid).flatten(1).sum(1).double()
        tot["loss"] += loss.double() * b
        tot["recon"] += recon.double() * b
        tot["kl"] += kl.double() * b
        tot["correct"] += hit.sum()
        tot["solid_correct"] += (hit & solid).sum()
        tot["solid"] += solid.sum()
        tot["pred_solid"] += pred_solid.sum()
        tot["inter"] += inter.sum()
        tot["union"] += union.sum()
        tot["iou_chunk"] += torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)).sum()
        n_chunks += b
        n_voxels += x.numel()
        mus.append(mu.float().cpu())
        labels.append(y)
    t = {k: v.item() for k, v in tot.items()}
    mu_all = torch.cat(mus)
    metrics = {
        "loss": t["loss"] / n_chunks,
        "recon": t["recon"] / n_chunks,
        "kl": t["kl"] / n_chunks,
        "nll": t["nll"] / n_chunks,
        "neg_elbo": (t["nll"] + t["kl"]) / n_chunks,
        "acc": t["correct"] / n_voxels,
        "solid_acc": t["solid_correct"] / max(t["solid"], 1),
        "occ_iou": t["inter"] / max(t["union"], 1),
        "occ_iou_chunk": t["iou_chunk"] / n_chunks,
        "true_fill": t["solid"] / n_voxels,
        "pred_fill": t["pred_solid"] / n_voxels,
        "active_units": int((mu_all.var(0) > 0.01).sum()),
        "num_chunks": n_chunks,
    }
    return metrics, mu_all.numpy(), torch.cat(labels).numpy()


@torch.no_grad()
def encode_stream(model, cfg, split, device, with_hist=False, max_batches=None, batch_size=None):
    """mu (and log_var) for every chunk of a split, plus optional per-chunk block-type counts [N, C]."""
    model.eval()
    mus, log_vars, labels, hists = [], [], [], []
    num_classes = model.embed.num_embeddings
    for x, y in iterate_batches(cfg.data_path, split, batch_size or 4 * cfg.eval_batch_size, shuffle=False,
                                mix=cfg.mix, max_batches=max_batches):
        x = x.to(device, non_blocking=True).long()
        with autocast(device, cfg.amp_dtype):
            mu, log_var = model.encode(x)
        mus.append(mu.float().cpu())
        log_vars.append(log_var.float().cpu())
        labels.append(y)
        if with_hist:
            flat = x.flatten(1)
            h = torch.zeros(len(x), num_classes, device=device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
            hists.append(h.to(torch.int32).cpu())
    out = {"mu": torch.cat(mus).numpy(), "log_var": torch.cat(log_vars).numpy(), "label": torch.cat(labels).numpy()}
    if with_hist:
        out["hist"] = torch.cat(hists).numpy()
    return out


@torch.no_grad()
def encode_array(model, voxels: np.ndarray, device, amp_dtype="float16", batch_size=128):
    model.eval()
    mus, log_vars = [], []
    for i in range(0, len(voxels), batch_size):
        x = torch.from_numpy(voxels[i:i + batch_size]).to(device).long()
        with autocast(device, amp_dtype):
            mu, log_var = model.encode(x)
        mus.append(mu.float().cpu())
        log_vars.append(log_var.float().cpu())
    return torch.cat(mus), torch.cat(log_vars)


@torch.no_grad()
def decode_ids(model, z: torch.Tensor, device, amp_dtype="float16", batch_size=64) -> np.ndarray:
    """Most likely block at every voxel, as uint8 [N,32,32,32]."""
    model.eval()
    out = []
    for i in range(0, len(z), batch_size):
        with autocast(device, amp_dtype):
            logits = model.decode(z[i:i + batch_size].to(device).float())
        out.append(model.predict(logits).to(torch.uint8).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 32, 32, 32), np.uint8)


# ---------------------------------------------------------------------------------------- structure
def chunk_structure(chunk: np.ndarray, up_axis: int = 1) -> dict:
    """Connected pieces of non-air blocks (6-connectivity).

    - enclosed: blocks in pieces touching no face of the chunk (the notebook's "floating" definition: a piece
      touching a face could be held up by a neighbouring chunk)
    - ungrounded: blocks in pieces not touching the bottom face (stricter, gravity-based)
    """
    solid = chunk != 0
    blocks = int(solid.sum())
    if blocks == 0:
        return {"blocks": 0, "components": 0, "enclosed": 0, "ungrounded": 0, "largest": 0}
    lab, n = ndimage.label(solid)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    touch = np.zeros(n + 1, bool)
    for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]):
        touch[face.ravel()] = True
    grounded = np.zeros(n + 1, bool)
    grounded[np.take(lab, 0, axis=up_axis).ravel()] = True
    return {
        "blocks": blocks,
        "components": int(n),
        "enclosed": int(sizes[1:][~touch[1:]].sum()),
        "ungrounded": int(sizes[1:][~grounded[1:]].sum()),
        "largest": int(sizes[1:].max()),
    }


def structure_arrays(chunks: np.ndarray, up_axis: int = 1) -> dict:
    """Per-chunk structure stats as arrays (fractions are NaN for empty chunks)."""
    rows = [chunk_structure(c, up_axis) for c in chunks]
    blocks = np.array([r["blocks"] for r in rows], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "fill": blocks / chunks[0].size if len(chunks) else blocks,
            "blocks": blocks,
            "components": np.array([r["components"] for r in rows], float),
            "floating_frac": np.array([r["enclosed"] for r in rows]) / blocks,
            "ungrounded_frac": np.array([r["ungrounded"] for r in rows]) / blocks,
            "largest_frac": np.array([r["largest"] for r in rows]) / blocks,
            "enclosed": np.array([r["enclosed"] for r in rows], float),
            "ungrounded": np.array([r["ungrounded"] for r in rows], float),
        }


def structure_summary(chunks: np.ndarray, up_axis: int = 1) -> dict:
    s = structure_arrays(chunks, up_axis)
    total = max(s["blocks"].sum(), 1)
    return {
        "n": int(len(chunks)),
        "mean_fill": float(s["fill"].mean()),
        "empty_chunks": float((s["blocks"] == 0).mean()),
        "floating": float(s["enclosed"].sum() / total),          # pooled over blocks, as in the notebook
        "ungrounded": float(s["ungrounded"].sum() / total),
        "mean_components": float(s["components"].mean()),
        "mean_largest_frac": float(np.nanmean(s["largest_frac"])) if np.isfinite(s["largest_frac"]).any() else float("nan"),
    }


def distribution_distances(real: np.ndarray, fake: np.ndarray, num_classes: int) -> dict:
    """Fill-distribution Wasserstein distance and block-type total-variation distance (air excluded)."""
    real_fill = (real != 0).reshape(len(real), -1).mean(1)
    fake_fill = (fake != 0).reshape(len(fake), -1).mean(1)
    rc = np.bincount(real.ravel(), minlength=num_classes)[1:].astype(float)
    fc = np.bincount(fake.ravel(), minlength=num_classes)[1:].astype(float)
    return {
        "real_fill": float(real_fill.mean()),
        "fake_fill": float(fake_fill.mean()),
        "fill_distance": float(wasserstein_distance(real_fill, fake_fill)),
        "block_distance": float(0.5 * np.abs(rc / max(rc.sum(), 1) - fc / max(fc.sum(), 1)).sum()),
    }
