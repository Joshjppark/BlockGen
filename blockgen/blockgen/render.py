"""A small GPU voxel renderer used for render-based FID / precision / recall and for quick image grids.

Orthographic ray marching from a few fixed camera angles (default: four azimuths at 30 degrees elevation).
Each pixel takes the colour of the first block its ray hits, shaded by which face it hit (top / side / front)
and darkened slightly with depth. Air is background.

There are no Minecraft textures in the data, so each block class gets a fixed pseudo-random colour (seeded).
Real and generated chunks go through the same renderer and palette, so FID compares like with like, but the
numbers are not comparable with FIDs computed on in-game screenshots.
"""
from __future__ import annotations

import math

import torch

CHUNK = 32
BACKGROUND = (0.92, 0.92, 0.92)


def make_palette(num_classes: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 0.12 + 0.82 * torch.rand(num_classes, 3, generator=g)


class VoxelRenderer:
    def __init__(self, num_classes=256, size=128, views=((45, 30), (135, 30), (225, 30), (315, 30)), step=0.25,
                 up_axis=1, device="cpu", palette_seed=0):
        if up_axis != 1:
            raise NotImplementedError("chunks are stored with axis 1 vertical")
        self.size, self.views, self.device = size, list(views), torch.device(device)
        self.palette = make_palette(num_classes, palette_seed).to(self.device)
        self.background = torch.tensor(BACKGROUND, device=self.device)
        radius = CHUNK * math.sqrt(3) / 2 + 0.5
        n_steps = int(math.ceil(2 * radius / step)) + 1
        self.n_steps = n_steps
        center = torch.full((3,), CHUNK / 2, dtype=torch.float64)
        lin = torch.linspace(-1, 1, size, dtype=torch.float64)
        v, u = torch.meshgrid(-lin, lin, indexing="ij")          # row 0 is the top of the image
        t = torch.arange(n_steps, dtype=torch.float64) * step
        self.flat_idx, self.face, self.depth = [], [], []
        for az, el in self.views:
            a, e = math.radians(az), math.radians(el)
            d = -torch.tensor([math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)], dtype=torch.float64)
            right = torch.linalg.cross(d, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))
            right = right / right.norm()
            up = torch.linalg.cross(right, d)
            origin = (center - radius * d + radius * (u[..., None] * right + v[..., None] * up)).reshape(-1, 1, 3)
            pts = origin + t[None, :, None] * d                    # [H*W, S, 3]
            idx = torch.floor(pts).long()
            inside = ((idx >= 0) & (idx < CHUNK)).all(-1)
            flat = idx[..., 0] * CHUNK * CHUNK + idx[..., 1] * CHUNK + idx[..., 2]
            flat = torch.where(inside, flat, torch.full_like(flat, CHUNK ** 3))   # sentinel -> padded air cell
            changed = torch.zeros_like(idx, dtype=torch.bool)
            changed[:, 1:] = idx[:, 1:] != idx[:, :-1]
            # axis whose voxel boundary was crossed when entering this sample (1 = y = top face; 3 = none)
            face = torch.where(changed[..., 1], 1, torch.where(changed[..., 0], 0, torch.where(changed[..., 2], 2, 3)))
            self.flat_idx.append(flat.to(torch.int64).to(self.device))
            self.face.append(face.to(torch.int8).to(self.device))
            self.depth.append((t / t[-1]).float().to(self.device))
        self.shade = torch.tensor([0.78, 1.0, 0.62, 0.9], device=self.device)   # x-face, top, z-face, unknown

    @torch.no_grad()
    def __call__(self, chunks: torch.Tensor) -> torch.Tensor:
        """chunks: integer [B,32,32,32] (axis 1 up). Returns [B*V, 3, size, size] in [0,1], views innermost."""
        chunks = chunks.to(self.device)
        b = chunks.shape[0]
        padded = torch.cat([chunks.reshape(b, -1).long(), torch.zeros(b, 1, dtype=torch.long, device=self.device)], 1)
        out = []
        for flat, face, depth in zip(self.flat_idx, self.face, self.depth):
            hw, s = flat.shape
            ids = torch.gather(padded, 1, flat.reshape(1, -1).expand(b, -1)).reshape(b, hw, s)
            occ = ids != 0
            hit = occ.any(-1)
            first = occ.to(torch.int32).argmax(-1)                 # first occupied sample along each ray
            block = torch.gather(ids, 2, first[..., None])[..., 0]
            face_hit = face.long()[torch.arange(hw, device=self.device)[None], first]
            shade = self.shade[face_hit] * (1.0 - 0.3 * depth[first])
            color = self.palette[block] * shade[..., None]
            color = torch.where(hit[..., None], color, self.background)
            out.append(color.reshape(b, self.size, self.size, 3).permute(0, 3, 1, 2))
        return torch.stack(out, 1).reshape(b * len(self.views), 3, self.size, self.size).clamp(0, 1)
