"""Inception features, FID, and improved precision / recall (Kynkaanniemi et al., 2019) for rendered chunks.

Features are the 2048-d pool features of torchvision's ImageNet InceptionV3 (weights download once, ~100 MB, to
~/.cache/torch). That network is close to, but not the same as, the TF-ported one used for published FIDs, so use
these numbers to compare our own models and baselines with each other.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InceptionFeatures:
    def __init__(self, device, weights: str = "imagenet"):
        from torchvision.models import Inception_V3_Weights, inception_v3
        if weights == "imagenet":
            model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        elif weights == "random":   # smoke tests only: no download, meaningless numbers
            model = inception_v3(weights=None, aux_logits=False, init_weights=True)
        else:
            raise ValueError(weights)
        model.fc = nn.Identity()
        self.model = model.eval().to(device)
        self.device = device
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, batch_size: int = 200) -> torch.Tensor:
        feats = []
        for i in range(0, len(images), batch_size):
            x = images[i:i + batch_size].to(self.device).float()
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
            feats.append(self.model((x - self.mean) / self.std).float().cpu())
        return torch.cat(feats)


def frechet_distance(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    mu1, mu2 = feats_a.mean(0), feats_b.mean(0)
    s1, s2 = np.cov(feats_a, rowvar=False), np.cov(feats_b, rowvar=False)
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        offset = np.eye(s1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((s1 + offset) @ (s2 + offset))
    covmean = np.real(covmean)
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


@torch.no_grad()
def _knn_radii(feats: torch.Tensor, k: int, block: int) -> torch.Tensor:
    radii = []
    for i in range(0, len(feats), block):
        d = torch.cdist(feats[i:i + block], feats)
        radii.append(d.topk(k + 1, largest=False).values[:, k])   # k+1: the point itself is at distance 0
    return torch.cat(radii)


@torch.no_grad()
def _inside_manifold(query: torch.Tensor, ref: torch.Tensor, ref_radii: torch.Tensor, block: int) -> torch.Tensor:
    inside = []
    for i in range(0, len(query), block):
        d = torch.cdist(query[i:i + block], ref)
        inside.append((d <= ref_radii[None]).any(1))
    return torch.cat(inside)


def precision_recall(real: np.ndarray, fake: np.ndarray, k: int = 3, device="cpu", block: int = 2048) -> dict:
    """Precision: share of generated samples inside the real manifold. Recall: share of real samples inside the
    generated manifold. Manifolds are unions of k-NN balls."""
    r = torch.from_numpy(real).to(device).float()
    f = torch.from_numpy(fake).to(device).float()
    r_radii, f_radii = _knn_radii(r, k, block), _knn_radii(f, k, block)
    return {
        "precision": float(_inside_manifold(f, r, r_radii, block).float().mean()),
        "recall": float(_inside_manifold(r, f, f_radii, block).float().mean()),
    }
