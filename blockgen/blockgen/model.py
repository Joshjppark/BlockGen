"""The 3D convolutional VAE from train_vae.ipynb (7.10M parameters at the midterm settings), plus the variants
named under "future directions" in the midterm report.

With the default options the modules, names and construction order are exactly the notebook's, so the midterm
``vae_last.pt`` loads directly. Options:

- ``decoder="factorized"``: predict occupancy and block type separately. Output channel 0 is an occupancy logit,
  channels 1..C-1 are block-type logits (used only where a block is present). Same output shape as the joint
  decoder, so ``log_probs`` / ``predict`` hide the difference from the rest of the code.
- ``latent_grid=g``: replace the single latent vector with a g x g x g grid of ``latent_channels``-dim vectors
  (the encoder stops at g^3; 1x1x1 convolutions map to mu / log sigma^2 and back). Latents are always passed
  around flattened, ``[B, latent_channels * g^3]``.
- ``prior="vamp"``: VampPrior (Tomczak & Welling, 2018), p(z) = 1/K sum_k q(z | u_k) with K learned
  pseudo-inputs. The pseudo-inputs live in the 16-dim block-embedding space at ``vamp_res``^3 resolution and are
  upsampled to 32^3 (a full-resolution pseudo-input would cost 0.5M parameters each). BatchNorm uses its running
  statistics while encoding them, so the pseudo-inputs do not leak into the batch statistics.

Every variant exposes the same interface: ``encode`` -> flattened (mu, log_var); ``decode(z)`` -> output tensor;
``log_probs(out)`` -> normalised per-voxel log-probabilities over all C classes; ``predict(out)`` -> block ids;
``sample_prior(n, generator)``; ``latent_dim``.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 32


def _down_block(cin, cout):
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm3d(cout),
        nn.LeakyReLU(),
        nn.Conv3d(cout, cout, kernel_size=3, padding=1),
        nn.BatchNorm3d(cout),
        nn.LeakyReLU(),
    )


def _up_block(cin, cout):
    return nn.Sequential(
        nn.ConvTranspose3d(cin, cout, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.BatchNorm3d(cout),
        nn.LeakyReLU(),
        nn.Conv3d(cout, cout, kernel_size=3, padding=1),
        nn.BatchNorm3d(cout),
        nn.LeakyReLU(),
    )


class VAE3D(nn.Module):
    def __init__(self, num_classes=256, embed_dim=16, latent_dim=256, hidden_dims=(32, 64, 128, 256),
                 decoder="joint", latent_grid=0, latent_channels=4, prior="standard", vamp_components=64,
                 vamp_res=8):
        super().__init__()
        if decoder not in ("joint", "factorized"):
            raise ValueError(f"decoder must be 'joint' or 'factorized', not {decoder!r}")
        if prior not in ("standard", "vamp"):
            raise ValueError(f"prior must be 'standard' or 'vamp', not {prior!r}")
        self.num_classes, self.decoder_type, self.prior = num_classes, decoder, prior
        self.latent_grid, self.latent_channels = latent_grid, latent_channels

        if latent_grid:
            n_down = int(round(math.log2(CHUNK / latent_grid)))
            if 2 ** n_down * latent_grid != CHUNK or not 1 <= n_down <= len(hidden_dims):
                raise ValueError(f"latent_grid={latent_grid} needs 32/g to be a power of two with at most "
                                 f"{len(hidden_dims)} downsampling blocks")
            hidden_dims = list(hidden_dims)[:n_down]
            self.latent_dim = latent_channels * latent_grid ** 3
        else:
            hidden_dims = list(hidden_dims)
            self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.bottleneck = CHUNK // 2 ** len(hidden_dims)
        if self.bottleneck < 1 or CHUNK % 2 ** len(hidden_dims):
            raise ValueError(f"{len(hidden_dims)} downsampling blocks do not fit a {CHUNK}^3 chunk")
        flat = hidden_dims[-1] * self.bottleneck ** 3

        # Module creation order matches the notebook for the default (vector, joint, standard) model.
        self.embed = nn.Embedding(num_classes, embed_dim)
        modules, cin = [], embed_dim
        for h in hidden_dims:
            modules.append(_down_block(cin, h))
            cin = h
        self.encoder = nn.Sequential(*modules)
        if latent_grid:
            self.to_mu = nn.Conv3d(hidden_dims[-1], latent_channels, kernel_size=1)
            self.to_var = nn.Conv3d(hidden_dims[-1], latent_channels, kernel_size=1)
            self.from_z = nn.Conv3d(latent_channels, hidden_dims[-1], kernel_size=1)
        else:
            self.fc_mu = nn.Linear(flat, latent_dim)
            self.fc_var = nn.Linear(flat, latent_dim)
            self.decoder_input = nn.Linear(latent_dim, flat)

        rev = list(reversed(hidden_dims))
        modules = [_up_block(rev[i], rev[i + 1]) for i in range(len(rev) - 1)]
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(rev[-1], rev[-1], kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm3d(rev[-1]),
            nn.LeakyReLU(),
            nn.Conv3d(rev[-1], num_classes, kernel_size=3, padding=1),   # factorized: 1 occupancy + (C-1) types
        ))
        self.decoder = nn.Sequential(*modules)

        if prior == "vamp":
            self.vamp_res = vamp_res
            self.pseudo_inputs = nn.Parameter(
                torch.randn(vamp_components, embed_dim, vamp_res, vamp_res, vamp_res) * self.embed.weight.std().item())

    # ------------------------------------------------------------------ encoder / decoder
    def encode_embedded(self, h):
        h = self.encoder(h)
        if self.latent_grid:
            return self.to_mu(h).flatten(1), self.to_var(h).flatten(1)
        h = torch.flatten(h, start_dim=1)
        return self.fc_mu(h), self.fc_var(h)

    def encode(self, x):
        return self.encode_embedded(self.embed(x).permute(0, 4, 1, 2, 3))

    def decode(self, z):
        if self.latent_grid:
            g = self.latent_grid
            h = self.from_z(z.view(-1, self.latent_channels, g, g, g))
        else:
            b = self.bottleneck
            h = self.decoder_input(z).view(-1, self.hidden_dims[-1], b, b, b)
        return self.decoder(h)

    @staticmethod
    def reparameterize(mu, log_var):
        std = torch.exp(0.5 * log_var)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        """Returns (decoder output, mu, log_var, z)."""
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var, z

    # ------------------------------------------------------------------ output distribution
    def log_probs(self, out):
        """Normalised log p(block | z) at every voxel, [B, C, 32, 32, 32] (float32)."""
        out = out.float()
        if self.decoder_type == "joint":
            return F.log_softmax(out, dim=1)
        occ = out[:, :1]
        return torch.cat([F.logsigmoid(-occ), F.logsigmoid(occ) + F.log_softmax(out[:, 1:], dim=1)], dim=1)

    def predict(self, out):
        """Most likely block per voxel. Factorized: a block where p(occupied) > 0.5, then its most likely type."""
        if self.decoder_type == "joint":
            return out.argmax(1)
        typ = out[:, 1:].argmax(1) + 1
        return torch.where(out[:, 0] > 0, typ, torch.zeros_like(typ))

    # ------------------------------------------------------------------ prior
    @contextmanager
    def _frozen_batchnorm(self):
        bns = [m for m in self.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.training]
        for m in bns:
            m.eval()
        try:
            yield
        finally:
            for m in bns:
                m.train()

    def pseudo_posteriors(self):
        """VampPrior components: (mu_k, log_var_k), each [K, latent_dim]."""
        h = F.interpolate(self.pseudo_inputs, size=(CHUNK,) * 3, mode="trilinear", align_corners=False)
        with self._frozen_batchnorm():
            return self.encode_embedded(h)

    def log_prior(self, z):
        """log p(z) per sample, [B]."""
        if self.prior == "standard":
            return -0.5 * (z.pow(2) + math.log(2 * math.pi)).sum(1)
        mu_k, lv_k = self.pseudo_posteriors()
        mu_k, lv_k = mu_k.float(), lv_k.float()
        z = z.float()[:, None]                                          # [B, 1, D]
        log_n = -0.5 * (math.log(2 * math.pi) + lv_k[None] + (z - mu_k[None]).pow(2) / lv_k[None].exp()).sum(-1)
        return torch.logsumexp(log_n, dim=1) - math.log(mu_k.shape[0])

    @torch.no_grad()
    def sample_prior(self, n, generator=None):
        """n latent vectors from the prior, on the CPU."""
        if self.prior == "standard":
            return torch.randn(n, self.latent_dim, generator=generator)
        was_training = self.training
        self.eval()
        mu_k, lv_k = (t.float().cpu() for t in self.pseudo_posteriors())
        self.train(was_training)
        k = torch.randint(len(mu_k), (n,), generator=generator)
        eps = torch.randn(n, self.latent_dim, generator=generator)
        return mu_k[k] + (0.5 * lv_k[k]).exp() * eps


def build_model(cfg, num_classes: int) -> VAE3D:
    return VAE3D(num_classes, cfg.embed_dim, cfg.latent_dim, cfg.hidden_dims, decoder=cfg.decoder,
                 latent_grid=cfg.latent_grid, latent_channels=cfg.latent_channels, prior=cfg.prior,
                 vamp_components=cfg.vamp_components, vamp_res=cfg.vamp_res)


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
