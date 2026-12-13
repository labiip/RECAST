"""Laplacian basis + Poisson GLM helpers used by XORTH scoring."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors


def laplacian_basis(coords, k_nn=10, k_max=1001, device="cuda:0"):
    n = coords.shape[0]
    ind = NearestNeighbors(n_neighbors=k_nn + 1).fit(coords).kneighbors(coords)[1][:, 1:]
    w = sp.csr_matrix((np.ones(n * k_nn), (np.repeat(np.arange(n), k_nn), ind.ravel())), shape=(n, n))
    w = ((w + w.T) > 0).astype(np.float64)
    dinv = sp.diags(1.0 / np.sqrt(np.asarray(w.sum(axis=1)).ravel()))
    m = torch.as_tensor((dinv @ w @ dinv).toarray(), dtype=torch.float64, device=device)
    evals, evecs = torch.linalg.eigh(m)
    order = torch.argsort(evals, descending=True)
    return evecs[:, order][:, 1:k_max].float()


def _lib(lib, device):
    return torch.as_tensor(np.asarray(lib, dtype=np.float64), dtype=torch.float32, device=device).clamp_min(1.0)


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def poisson_glm(y, off, x, ridge=1.0, n_iter=25, chunk=128, tol=1e-5):
    """IRLS for log mu = off + x @ beta per column of y (n, G)."""
    p = x.shape[1]
    pen = torch.full((p,), ridge, dtype=x.dtype, device=x.device)
    pen[0] = 0.0
    pen = torch.diag(pen)
    out = []
    for s in range(0, y.shape[1], chunk):
        yc = y[:, s:s + chunk]
        beta = torch.zeros(yc.shape[1], p, dtype=x.dtype, device=x.device)
        beta[:, 0] = torch.log((yc.mean(0) + 1e-3) / off.exp().mean())
        for _ in range(n_iter):
            eta = (x @ beta.T + off[:, None]).clamp(-20, 20)
            mu = eta.exp()
            z = eta - off[:, None] + (yc - mu) / mu
            xtwx = torch.einsum("np,ng,nq->gpq", x, mu, x) + pen
            new = torch.linalg.solve(xtwx, torch.einsum("np,ng->gp", x, mu * z))
            done = (new - beta).abs().max() < tol
            beta = new
            if done:
                break
        out.append(beta)
    return torch.cat(out)
