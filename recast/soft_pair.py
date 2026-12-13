"""SoftE19 cross-reconstruction pairing (expectation over k spatial neighbours)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.utils.checkpoint import checkpoint

from counterfactual_spatial_cvae._loss import zinb_reconstruction_loss

from .spectral import _dense

# Soft candidates scored in checkpointed chunks (memory vs softE19 k=19).
CHUNK = 5


class SoftPair(nn.Module):
    def __init__(self, beta_z, learn):
        super().__init__()
        self.beta_d = nn.Parameter(torch.zeros(()), requires_grad=learn)
        self.beta_z = nn.Parameter(torch.tensor(float(beta_z)), requires_grad=learn)


def soft_candidates(own_anchor, other, k, sigma, spacing):
    d, j = cKDTree(other).query(other[own_anchor], k=k)
    return j, -(d ** 2) / (2 * (sigma * spacing) ** 2)


def candidate_nll(x, lib, scale, theta, gate):
    n, k, g = x.shape
    return zinb_reconstruction_loss(
        x.reshape(n * k, g),
        mu=(scale.unsqueeze(1) * lib.unsqueeze(-1)).reshape(n * k, g),
        theta=theta.unsqueeze(1).expand(n, k, g).reshape(n * k, g),
        gate_logits=gate.unsqueeze(1).expand(n, k, g).reshape(n * k, g),
        reduction="sum",
    ).view(n, k)


def install_cross(model, cross):
    """Oracle-phase losses with soft cross term."""
    dev = model.device

    def obl(X_A_log, X_B_log, X_A_counts, X_B_counts, coords_A, coords_B, libA, libB, idx_a, idx_b):
        m_ab = model.match_a_to_b[idx_a]
        m_ba = model.match_b_to_a[idx_b]
        with torch.no_grad():
            mu_A = model._encode_mu(X_A_log, "A")
            mu_B = model._encode_mu(X_B_log, "B")
            mu_B_m = model._encode_mu(model._rows(model.X_B_log, m_ab), "B")
            mu_A_m = model._encode_mu(model._rows(model.X_A_log, m_ba), "A")
            g_a, g_b = model._shared_gate(idx_a, idx_b)
            z_A = mu_A + 0.5 * g_a * (mu_B_m - mu_A)
            z_B = mu_B + 0.5 * g_b * (mu_A_m - mu_B)
        n = z_A.shape[0]
        out_AA = model._decode_z(z_A, torch.zeros(n, dtype=torch.long, device=dev), coords_A, libA)
        out_BB = model._decode_z(z_B, torch.ones(n, dtype=torch.long, device=dev), coords_B, libB)
        recon_A = zinb_reconstruction_loss(
            X_A_counts, mu=out_AA["px_rna_scale"], theta=out_AA["px_rna_rate"].exp(),
            gate_logits=out_AA["px_rna_dropout"], reduction="mean")
        recon_B = zinb_reconstruction_loss(
            X_B_counts, mu=out_BB["px_rna_scale"], theta=out_BB["px_rna_rate"].exp(),
            gate_logits=out_BB["px_rna_dropout"], reduction="mean")
        wa, wb = model._batch_pair_weights(idx_a, idx_b)
        return {
            "recon_A": recon_A, "recon_B": recon_B,
            "cross_A": model._weighted_rows(cross("A", z_A, mu_A, coords_A, idx_a), wa),
            "cross_B": model._weighted_rows(cross("B", z_B, mu_B, coords_B, idx_b), wb),
        }

    model._oracle_batch_losses = obl


def attach_soft(model, ad0, ad1, k=19, sigma=2.0, mode="E", beta_z=0.0, learn=False, h_frac=0.5):
    ca = np.asarray(ad0.obsm["spatial"], float)[:, :2]
    cb = np.asarray(ad1.obsm["spatial"], float)[:, :2]
    spacing = float(np.median(cKDTree(cb).query(cb, k=2)[0][:, 1]))
    dev = model.device
    j_ab, w_ab = soft_candidates(model.match_a_to_b.cpu().numpy(), cb, k, sigma, spacing)
    j_ba, w_ba = soft_candidates(model.match_b_to_a.cpu().numpy(), ca, k, sigma, spacing)
    cand = {"A": torch.as_tensor(j_ab, device=dev), "B": torch.as_tensor(j_ba, device=dev)}
    logw = {
        "A": torch.as_tensor(w_ab, dtype=torch.float32, device=dev),
        "B": torch.as_tensor(w_ba, dtype=torch.float32, device=dev),
    }
    model.add_module("soft_pair", SoftPair(beta_z, learn).to(dev))
    h_min = h_frac * np.log(k)

    def cross(side, z, mu_self, coords, idx):
        c = cand[side][idx]
        n = c.shape[0]
        other_counts, other_log = (
            (model.X_B_counts, model.X_B_log) if side == "A" else (model.X_A_counts, model.X_A_log)
        )
        lib_o = (model.libB_global if side == "A" else model.libA_global)[c.reshape(-1)].view(n, k)
        cond = torch.ones(n, dtype=torch.long, device=dev) if side == "A" else torch.zeros(
            n, dtype=torch.long, device=dev)
        out = model._decode_z(z, cond, coords, torch.ones(n, device=dev))
        x = model._rows(other_counts, c.reshape(-1)).view(n, k, -1)
        g = x.shape[-1]
        args = (out["px_rna_scale"], out["px_rna_rate"].exp(), out["px_rna_dropout"])
        if k <= CHUNK:
            nll = candidate_nll(x, lib_o, *args)
        else:
            nll = torch.cat([
                checkpoint(candidate_nll, x[:, s:s + CHUNK], lib_o[:, s:s + CHUNK], *args,
                           use_reentrant=False)
                for s in range(0, k, CHUNK)
            ], 1)
        sp = model.soft_pair
        logits = sp.beta_d.exp() * logw[side][idx]
        if sp.beta_z.requires_grad or float(sp.beta_z) != 0.0:
            with torch.no_grad():
                mu_o = model._encode_mu(
                    model._rows(other_log, c.reshape(-1)), "B" if side == "A" else "A"
                ).view(n, k, -1)
                cos = F.cosine_similarity(mu_self.unsqueeze(1), mu_o, dim=-1)
            logits = logits + sp.beta_z * cos
        logpi = torch.log_softmax(logits, dim=1)
        if mode == "E":
            loss = (logpi.exp() * nll).sum(1) / g
        else:
            loss = -torch.logsumexp(logpi - nll, dim=1) / g
        if learn:
            ent = -(logpi.exp() * logpi).sum(1)
            loss = loss + torch.relu(h_min - ent)
        return loss

    install_cross(model, cross)
    return spacing


def gpu_rows(model):
    cache = {
        id(m): torch.as_tensor(_dense(m), dtype=torch.float32, device=model.device)
        for m in (model.X_A_counts, model.X_B_counts, model.X_A_log, model.X_B_log)
    }
    orig = model._rows

    def rows(matrix, idx):
        t = cache.get(id(matrix))
        return orig(matrix, idx) if t is None else t[idx.to(t.device)]

    model._rows = rows
