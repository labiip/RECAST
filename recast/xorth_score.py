"""XORTH / ORTH scoring from paired fold coefficient maps."""

from __future__ import annotations

import numpy as np
import torch

from .spectral import poisson_glm


def design(u, k, n, device):
    ones = torch.ones(n, 1, dtype=torch.float64, device=device)
    return torch.cat([ones, u[:, :k].double().to(device) * np.sqrt(n)], 1)


def coefs(ya, yb, la, lb, x, ridge=1.0):
    ba = poisson_glm(ya, la.log(), x, ridge)
    bb = poisson_glm(yb, lb.log(), x, ridge)
    return ba, bb


def pat_orth(ca, cb):
    na, nb = ca.norm(dim=1), cb.norm(dim=1)
    rho = (ca * cb).sum(1) / (na * nb + 1e-12)
    pat = 1 - rho.clamp(min=0) ** 2
    return pat, 0.5 * (na + nb) * pat.sqrt()


def cross_scores(c1, c2):
    """Cross-fold XORTH from per-side condA/condB coefficient dicts."""
    acc = {key: [] for key in ("XE", "XO", "ORTH1", "ORTH2")}
    for side in ("A", "B"):
        a1, b1 = torch.as_tensor(c1[f"{side}_condA"]), torch.as_tensor(c1[f"{side}_condB"])
        a2, b2 = torch.as_tensor(c2[f"{side}_condA"]), torch.as_tensor(c2[f"{side}_condB"])
        d1, d2 = b1 - a1, b2 - a2
        m = a1 + b1 + a2 + b2
        m = m / (m.norm(dim=1, keepdim=True) + 1e-12)
        o1 = d1 - (d1 * m).sum(1, keepdim=True) * m
        o2 = d2 - (d2 * m).sum(1, keepdim=True) * m
        acc["XE"].append((d1 * d2).sum(1))
        acc["XO"].append((o1 * o2).sum(1))
        acc["ORTH1"].append(pat_orth(a1, b1)[1])
        acc["ORTH2"].append(pat_orth(a2, b2)[1])
    res = {k: torch.stack(v).mean(0).numpy() for k, v in acc.items()}
    res["XORTH"] = np.sign(res["XO"]) * np.sqrt(np.abs(res["XO"]))
    return res
