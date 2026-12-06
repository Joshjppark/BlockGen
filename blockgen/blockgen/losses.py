"""Training objective (Eq. 3 of the midterm report) for every model variant.

    L = weighted reconstruction + beta_t * KL term

- joint decoder: class-weighted cross-entropy over all C classes (exactly the notebook's loss);
- factorized decoder: occupancy BCE (``occ_pos_weight`` on "block present") + class-weighted cross-entropy of the
  block type over the voxels that hold a block;
- standard prior: KL in closed form, free bits on the batch-averaged KL of each dimension;
- VampPrior: single-sample estimate log q(z|x) - log p(z) (free bits do not apply; there is no per-dimension KL).

Because the weighted reconstruction differs between variants, ``nll_per_chunk`` gives the plain (unweighted)
negative log-likelihood, which together with the KL is comparable across all runs (nats per chunk).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def class_weights(block_counts, power=0.5, eps=1e-4, device="cpu") -> torch.Tensor:
    """w_c ~ (p_c + eps)^-power, normalised so the expected weight of a voxel is 1.

    At the midterm settings this gives about 0.27 for air and 22.7 for the rarest class.
    """
    counts = torch.tensor(block_counts, dtype=torch.float64)
    freqs = counts / counts.sum()
    weights = (freqs + eps) ** -power
    weights = weights / (weights * freqs).sum()
    return weights.float().to(device)


def make_weights(info: dict, cfg, device="cpu") -> dict:
    """{"joint": weights over all C classes, "type": weights over the C-1 block types (air excluded)}."""
    counts = info["block_counts"]
    return {
        "joint": class_weights(counts, cfg.class_weight_power, cfg.class_weight_eps, device),
        "type": class_weights(counts[1:], cfg.class_weight_power, cfg.class_weight_eps, device),
        "occ_pos_weight": torch.tensor(cfg.occ_pos_weight, device=device),
    }


def kl_warmup(step: int, max_beta: float, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return max_beta
    return max_beta * min(1.0, step / warmup_steps)


def recon_term(model, out, x, weights) -> torch.Tensor:
    """Weighted reconstruction loss per chunk (averaged over the batch)."""
    b = x.shape[0]
    if model.decoder_type == "joint":
        return F.cross_entropy(out.float(), x, weight=weights["joint"], reduction="sum") / b
    occ, typ = out[:, 0].float(), out[:, 1:].float()
    solid = x != 0
    bce = F.binary_cross_entropy_with_logits(occ, solid.float(), pos_weight=weights["occ_pos_weight"], reduction="sum")
    ce = F.cross_entropy(typ, (x - 1).clamp(min=0), weight=weights["type"], reduction="none")
    return (bce + (ce * solid).sum()) / b


def kl_term(model, mu, log_var, z, free_bits):
    """Returns (KL used in the loss, raw KL per chunk)."""
    mu, log_var = mu.float(), log_var.float()
    if model.prior == "standard":
        kl_per_dim = 0.5 * (mu ** 2 + log_var.exp() - 1 - log_var).mean(0)
        kl_free = torch.clamp(kl_per_dim, min=free_bits).sum() if free_bits > 0 else kl_per_dim.sum()
        return kl_free, kl_per_dim.sum()
    log_q = (-0.5 * (math.log(2 * math.pi) + log_var + (z.float() - mu) ** 2 / log_var.exp())).sum(1)
    kl = (log_q - model.log_prior(z)).mean()
    return kl, kl


def vae_objective(model, out, x, mu, log_var, z, beta, free_bits, weights):
    """Returns (total loss, weighted reconstruction, raw KL), each per chunk."""
    recon = recon_term(model, out, x, weights)
    kl_loss, kl_raw = kl_term(model, mu, log_var, z, free_bits)
    return recon + beta * kl_loss, recon, kl_raw


def nll_per_chunk(model, out, x) -> torch.Tensor:
    """Unweighted -log p(x | z) per chunk (sum over voxels, mean over the batch), in nats."""
    lp = model.log_probs(out)
    return -lp.gather(1, x[:, None]).sum() / x.shape[0]
