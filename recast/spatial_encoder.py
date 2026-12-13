"""Spatial-context encoder: h_i = f(x_i) + alpha g(mean_{j in N(i)} f(x_j))."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from .spectral import _dense

SPENC_K = 6


class SpatialContext(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.alpha = nn.Parameter(torch.ones(()))


class SpatialContextEncoder(nn.Module):
    def __init__(self, inner, ctx, x_dense, nbr):
        super().__init__()
        self.inner, self.ctx = inner, ctx
        gen = torch.Generator().manual_seed(0)
        r = torch.randn(x_dense.shape[1], generator=gen, dtype=torch.float64).to(x_dense.device)
        keys = x_dense.double() @ r
        srt, order = torch.sort(keys)
        self.register_buffer("x", x_dense, persistent=False)
        self.register_buffer("nbr", nbr, persistent=False)
        self.register_buffer("r", r, persistent=False)
        self.register_buffer("keys", srt, persistent=False)
        self.register_buffer("order", order, persistent=False)

    def spots(self, x):
        k = x.double() @ self.r
        pos = torch.searchsorted(self.keys, k).clamp(1, len(self.keys) - 1)
        left = (k - self.keys[pos - 1]).abs() <= (self.keys[pos] - k).abs()
        return self.order[torch.where(left, pos - 1, pos)]

    def forward(self, x):
        h = self.inner(x)
        nb = self.nbr[self.spots(x)]
        hn = self.inner(self.x[nb.reshape(-1)]).view(nb.shape[0], nb.shape[1], -1).mean(1)
        return h + self.ctx.alpha * self.ctx.g(hn)


def attach_spatial_encoder(model, ad0, ad1, k=SPENC_K):
    dev = model.device
    inner = model.encoder_A
    if model.encoder_B is not inner:
        raise RuntimeError("spatial-context encoder expects the shared encoder")
    ctx = SpatialContext(model.n_hidden).to(dev)
    model.add_module("spatial_ctx", ctx)
    wraps = []
    for ad, xlog in ((ad0, model.X_A_log), (ad1, model.X_B_log)):
        xy = np.asarray(ad.obsm["spatial"], float)[:, :2]
        nbr = cKDTree(xy).query(xy, k=k + 1)[1][:, 1:]
        x = torch.as_tensor(_dense(xlog), dtype=torch.float32, device=dev)
        enc = SpatialContextEncoder(inner, ctx, x, torch.as_tensor(nbr, dtype=torch.long, device=dev))
        with torch.no_grad():
            got = torch.cat([enc.spots(x[s:s + 2048]) for s in range(0, len(x), 2048)])
        bad = int((got != torch.arange(len(x), device=dev)).sum())
        if bad:
            raise RuntimeError(f"spatial-context encoder: {bad} rows not mapped back to their spot")
        wraps.append(enc)
    model.encoder_A, model.encoder_B = wraps
