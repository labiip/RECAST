from __future__ import annotations

import math
import random
from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Tuple

import anndata as ad
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from tqdm.auto import tqdm

from .config import ModelConfig, TrainingConfig, TrainingSchedule
from ._loss import zinb_reconstruction_loss
from ._spatial_cf import (
    SpatialCFContext,
    _log_cpm_torch,
    _prototype_distance_descriptor_torch,
    _soft_assign_torch,
    build_spatial_cf_context,
    expand_indices_with_neighbors,
    spatial_prototype_cf_loss,
)


def _to_dense_rowslice(matrix, idx: np.ndarray) -> np.ndarray:
    sub = matrix[idx]
    return sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -grad


class _StackEncoder(nn.Module):
    """MLP encoder matching the original SAE(encode_only) layout: Linear → LayerNorm → ReLU → Dropout."""

    def __init__(
        self,
        in_dim: int,
        hidden_stacks: Tuple[int, ...],
        dropout_rate: float,
        activation: type = nn.ReLU,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_stacks:
            layers += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                activation(),
                nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity(),
            ]
            prev = h
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CounterfactualSpatialCVAE(nn.Module):
    """
    Paired spatial counterfactual conditional VAE (two conditions, shared or split encoders).

    Expects AnnData objects after :func:`counterfactual_spatial_cvae.preprocess.prepare_paired_anndata`:
    ``layers['count']``, ``layers['log_norm']``, ``obs['library_size']``, ``obsm['spatial']``.
    """

    def __init__(
        self,
        adata_A: ad.AnnData,
        adata_B: ad.AnnData,
        config: Optional[ModelConfig] = None,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.cfg = config or ModelConfig()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.X_A_counts = adata_A.layers["count"]
        self.X_A_log = adata_A.layers["log_norm"]
        self.X_B_counts = adata_B.layers["count"]
        self.X_B_log = adata_B.layers["log_norm"]

        self.libA_global = torch.tensor(
            adata_A.obs["library_size"].values, dtype=torch.float32, device=self.device
        ).reshape(-1, 1)
        self.libB_global = torch.tensor(
            adata_B.obs["library_size"].values, dtype=torch.float32, device=self.device
        ).reshape(-1, 1)

        self.n_genes = self.X_A_counts.shape[1]
        self.nA = self.X_A_counts.shape[0]
        self.nB = self.X_B_counts.shape[0]
        self._ptrA = 0
        self._ptrB = 0

        self.coords_A = torch.as_tensor(adata_A.obsm["spatial"], dtype=torch.float32, device=self.device)
        self.coords_B = torch.as_tensor(adata_B.obsm["spatial"], dtype=torch.float32, device=self.device)

        hs = list(self.cfg.hidden_stacks)
        self.hidden_stacks = hs
        self.n_hidden = hs[-1]
        self.n_latent = self.cfg.n_latent

        enc = _StackEncoder(
            self.n_genes, tuple(hs), self.cfg.dropout_rate, nn.ReLU
        )
        self.encoder_A = enc
        if self.cfg.share_encoder:
            self.encoder_B = self.encoder_A
        else:
            self.encoder_B = _StackEncoder(
                self.n_genes, tuple(hs), self.cfg.dropout_rate, nn.ReLU
            )

        self.z_mean_fc = nn.Linear(self.n_hidden, self.n_latent)
        self.z_var_fc = nn.Linear(self.n_hidden, self.n_latent)

        self.h_dim = self.cfg.h_dim
        self.cond_emb = nn.Embedding(2, self.cfg.cond_emb_dim)
        self.n_freq = self.cfg.n_freq
        pos_dim = 2 + 2 * 2 * self.n_freq
        self.pos_backbone = nn.Sequential(
            nn.Linear(pos_dim, self.h_dim),
            nn.LayerNorm(self.h_dim),
            nn.LeakyReLU(),
            nn.Linear(self.h_dim, self.h_dim),
        )
        self.film_generator = nn.Sequential(
            nn.Linear(self.n_latent + self.cfg.cond_emb_dim + self.h_dim, self.cfg.film_hidden),
            nn.LeakyReLU(),
            nn.Linear(self.cfg.film_hidden, self.h_dim * 2),
        )

        decoder_stacks = hs[::-1]
        dec_layers: List[nn.Module] = []
        cur = self.h_dim
        for h_dim in decoder_stacks:
            dec_layers += [
                nn.Linear(cur, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
            ]
            cur = h_dim
        self.decoder_backbone = nn.Sequential(*dec_layers)
        final_h = decoder_stacks[-1]
        self.px_rna_scale_decoder = nn.Sequential(nn.Linear(final_h, self.n_genes), nn.Softplus())
        self.px_rna_rate_decoder = nn.Linear(final_h, self.n_genes)
        self.px_rna_dropout_decoder = nn.Linear(final_h, self.n_genes)

        self.spatial_cf_ctx: Optional[SpatialCFContext] = None
        if self.cfg.cf_loss_type == "spatial_prototype":
            x_a = _to_dense_rowslice(self.X_A_log, np.arange(self.nA))
            x_b = _to_dense_rowslice(self.X_B_log, np.arange(self.nB))
            aligned = self.cfg.cf_aligned_identity
            if aligned is None:
                aligned = self.nA == self.nB and "global_row" in adata_B.obs.columns
            self.spatial_cf_ctx = build_spatial_cf_context(
                x_a,
                x_b,
                np.asarray(adata_A.obsm["spatial"], dtype=np.float32),
                np.asarray(adata_B.obsm["spatial"], dtype=np.float32),
                self.cfg,
                obs_a=adata_A.obs,
                obs_b=adata_B.obs,
                aligned_identity=bool(aligned),
                device=self.device,
            )
            self._cf_log_once = True
            print(f"[SpatialCF] adaptive prototype_tau={self.spatial_cf_ctx.prototype_tau:.4f}")

        self.match_a_to_b, self.match_b_to_a = self._build_matching(adata_A, adata_B)

        self.cond_classifier = nn.Sequential(
            nn.Linear(self.n_latent, self.cfg.cond_adv_hidden),
            nn.LeakyReLU(),
            nn.Linear(self.cfg.cond_adv_hidden, 1),
        )

        self.to(self.device)
        self.trained_state_dict: Optional[Dict[str, Any]] = None

    def _pair_confidence(self, cost: Optional[np.ndarray], n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-pair loss weight and shared-z gate from match costs (all ones when unused)."""
        w = np.ones(n, dtype=np.float32)
        keep = np.ones(n, dtype=bool)
        if cost is not None:
            cost = np.asarray(cost, dtype=np.float64)
            if self.cfg.pair_weight_mode == "exp_cost":
                w = np.exp(-cost / (np.median(cost) + 1e-12)).astype(np.float32)
            elif self.cfg.pair_weight_mode != "none":
                raise ValueError(f"unknown pair_weight_mode {self.cfg.pair_weight_mode!r}")
            if self.cfg.pair_drop_frac > 0:
                keep = cost <= np.quantile(cost, 1.0 - self.cfg.pair_drop_frac)
                w = w * keep
        return (
            torch.as_tensor(w, dtype=torch.float32, device=self.device),
            torch.as_tensor(keep, dtype=torch.float32, device=self.device),
        )

    def _obs_matching(self, adata_A: ad.AnnData, adata_B: ad.AnnData) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        has = "pair_idx" in adata_A.obs.columns and "pair_idx" in adata_B.obs.columns
        use = self.cfg.pairing_from_obs
        if use is None:
            use = has
        if not use:
            return None
        if not has:
            raise KeyError("pairing_from_obs=True but obs['pair_idx'] is missing on adata_A or adata_B")
        m_ab = adata_A.obs["pair_idx"].to_numpy().astype(np.int64)
        m_ba = adata_B.obs["pair_idx"].to_numpy().astype(np.int64)
        if m_ab.min() < 0 or m_ab.max() >= self.nB or m_ba.min() < 0 or m_ba.max() >= self.nA:
            raise ValueError("obs['pair_idx'] out of range for the other slide")
        cost_a = adata_A.obs["pair_cost"].to_numpy() if "pair_cost" in adata_A.obs.columns else None
        cost_b = adata_B.obs["pair_cost"].to_numpy() if "pair_cost" in adata_B.obs.columns else None
        self.pair_w_a, self.pair_keep_a = self._pair_confidence(cost_a, self.nA)
        self.pair_w_b, self.pair_keep_b = self._pair_confidence(cost_b, self.nB)
        m_ab_t = torch.as_tensor(m_ab, dtype=torch.long, device=self.device)
        m_ba_t = torch.as_tensor(m_ba, dtype=torch.long, device=self.device)
        if self.spatial_cf_ctx is not None:
            self.spatial_cf_ctx.match_a_to_b = m_ab_t
            self.spatial_cf_ctx.match_b_to_a = m_ba_t
            self.spatial_cf_ctx.weight_a = self.pair_w_a.clamp_min(self.cfg.cf_match_min_weight)
            self.spatial_cf_ctx.weight_b = self.pair_w_b.clamp_min(self.cfg.cf_match_min_weight)
        return m_ab_t, m_ba_t

    def _batch_pair_weights(
        self, idx_a: torch.Tensor, idx_b: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Pair weights for a batch, rescaled to mean 1 so unweighted runs are unchanged."""
        if self.pair_w_a is None:
            return None, None
        wa = self.pair_w_a[idx_a]
        wb = self.pair_w_b[idx_b]
        return wa / wa.mean().clamp_min(1e-8), wb / wb.mean().clamp_min(1e-8)

    def _shared_gate(self, idx_a: torch.Tensor, idx_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """1 → z = 0.5 (mu + mu_matched); 0 (dropped pair) → z = own mu."""
        if self.pair_keep_a is None:
            one_a = torch.ones(idx_a.shape[0], 1, device=self.device)
            return one_a, torch.ones(idx_b.shape[0], 1, device=self.device)
        return self.pair_keep_a[idx_a].unsqueeze(1), self.pair_keep_b[idx_b].unsqueeze(1)

    @staticmethod
    def _weighted_rows(per_row: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
        return per_row if w is None else per_row * w

    @staticmethod
    def _row_mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x - y).pow(2).mean(dim=1)

    def _build_matching(self, adata_A: ad.AnnData, adata_B: ad.AnnData) -> Tuple[torch.Tensor, torch.Tensor]:
        """Spot correspondence used by the cross-reconstruction and latent-alignment losses."""
        self.pair_w_a = self.pair_w_b = self.pair_keep_a = self.pair_keep_b = None
        obs_match = self._obs_matching(adata_A, adata_B)
        if obs_match is not None:
            return obs_match
        if self.spatial_cf_ctx is not None:
            return self.spatial_cf_ctx.match_a_to_b, self.spatial_cf_ctx.match_b_to_a
        if self.nA == self.nB and self.cfg.cf_aligned_identity is not False:
            ident = torch.arange(self.nA, dtype=torch.long, device=self.device)
            return ident, ident.clone()
        from sklearn.neighbors import NearestNeighbors

        coords_a = np.asarray(adata_A.obsm["spatial"], dtype=np.float32)
        coords_b = np.asarray(adata_B.obsm["spatial"], dtype=np.float32)
        a_to_b = NearestNeighbors(n_neighbors=1).fit(coords_b).kneighbors(coords_a)[1].ravel()
        b_to_a = NearestNeighbors(n_neighbors=1).fit(coords_a).kneighbors(coords_b)[1].ravel()
        return (
            torch.as_tensor(a_to_b, dtype=torch.long, device=self.device),
            torch.as_tensor(b_to_a, dtype=torch.long, device=self.device),
        )

    def _rows(self, matrix, idx: torch.Tensor) -> torch.Tensor:
        idx_np = idx.detach().cpu().numpy()
        return torch.from_numpy(_to_dense_rowslice(matrix, idx_np)).float().to(self.device)

    def _cross_and_align_losses(
        self,
        outAB: Mapping,
        outBA: Mapping,
        mu_A: torch.Tensor,
        mu_B: torch.Tensor,
        z_A: torch.Tensor,
        z_B: torch.Tensor,
        libA: torch.Tensor,
        libB: torch.Tensor,
        idx_a: torch.Tensor,
        idx_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        m_ab = self.match_a_to_b[idx_a]
        m_ba = self.match_b_to_a[idx_b]

        # px_rna_scale = softplus(.) * lib; swap in the matched spot's library size.
        lib_b_m = self.libB_global[m_ab]
        lib_a_m = self.libA_global[m_ba]
        mu_ab = outAB["px_rna_scale"] / (libA + 1e-8) * lib_b_m
        mu_ba = outBA["px_rna_scale"] / (libB + 1e-8) * lib_a_m
        cross_A = zinb_reconstruction_loss(
            self._rows(self.X_B_counts, m_ab),
            mu=mu_ab,
            theta=outAB["px_rna_rate"].exp(),
            gate_logits=outAB["px_rna_dropout"],
            reduction="mean",
        )
        cross_B = zinb_reconstruction_loss(
            self._rows(self.X_A_counts, m_ba),
            mu=mu_ba,
            theta=outBA["px_rna_rate"].exp(),
            gate_logits=outBA["px_rna_dropout"],
            reduction="mean",
        )
        wa, wb = self._batch_pair_weights(idx_a, idx_b)
        cross_A = self._weighted_rows(cross_A, wa)
        cross_B = self._weighted_rows(cross_B, wb)

        mu_B_m = self.z_mean_fc(self._encode_batch(self._rows(self.X_B_log, m_ab), "B"))
        mu_A_m = self.z_mean_fc(self._encode_batch(self._rows(self.X_A_log, m_ba), "A"))
        align = 0.5 * (
            self._weighted_rows(self._row_mse(mu_A, mu_B_m), wa).mean()
            + self._weighted_rows(self._row_mse(mu_B, mu_A_m), wb).mean()
        )

        z_all = torch.cat([z_A, z_B], dim=0)
        labels = torch.cat(
            [torch.zeros(z_A.shape[0], device=self.device), torch.ones(z_B.shape[0], device=self.device)]
        )
        logits = self.cond_classifier(_GradReverse.apply(z_all)).squeeze(-1)
        cond_adv = F.binary_cross_entropy_with_logits(logits, labels)
        cond_acc = ((logits > 0).float() == labels).float().mean()

        return {
            "cross_A": cross_A,
            "cross_B": cross_B,
            "align": align,
            "cond_adv": cond_adv,
            "cond_acc": cond_acc.detach(),
        }

    @classmethod
    def from_adata(
        cls,
        adata_A: ad.AnnData,
        adata_B: ad.AnnData,
        *,
        model_config: Optional[ModelConfig] = None,
        device: str | torch.device = "cpu",
    ) -> CounterfactualSpatialCVAE:
        required = {"count", "log_norm"}
        for name, adata in ("A", adata_A), ("B", adata_B):
            missing = required - set(adata.layers.keys())
            if missing:
                raise KeyError(f"adata_{name} missing layers: {missing}")
            if "library_size" not in adata.obs:
                raise KeyError(f"adata_{name} missing obs['library_size']")
            if "spatial" not in adata.obsm:
                raise KeyError(f"adata_{name} missing obsm['spatial']")
        return cls(adata_A, adata_B, config=model_config, device=device)

    def _encode_batch(self, X_log: torch.Tensor, which: str) -> torch.Tensor:
        enc = self.encoder_A if which == "A" else self.encoder_B
        return enc(X_log)

    def _z_from_q(self, q: torch.Tensor, eps: float = 1e-4) -> Dict[str, torch.Tensor]:
        mu = self.z_mean_fc(q)
        var = torch.exp(self.z_var_fc(q)) + eps
        if self.training:
            z = Normal(mu, var.sqrt()).rsample()
        else:
            z = mu
        return {"mu": mu, "var": var, "z": z}

    def _get_sinusoidal_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        freq_bands = 2.0 ** torch.linspace(
            0, self.n_freq - 1, self.n_freq, device=coords.device
        )
        out = [coords]
        for freq in freq_bands:
            out.append(torch.sin(coords * freq * math.pi))
            out.append(torch.cos(coords * freq * math.pi))
        return torch.cat(out, dim=-1)

    def _decode_z(
        self,
        z: torch.Tensor,
        cond_idx: torch.Tensor,
        coords: torch.Tensor,
        lib_size: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pos_enc = self._get_sinusoidal_encoding(coords)
        canvas = self.pos_backbone(pos_enc)
        c_emb = self.cond_emb(cond_idx)
        film_input = torch.cat([z, c_emb, canvas], dim=1)
        film_params = self.film_generator(film_input)
        gamma, beta = torch.split(film_params, self.h_dim, dim=-1)
        modulated_h = (1 + gamma) * canvas + beta
        h = self.decoder_backbone(modulated_h)
        px_rna_scale = self.px_rna_scale_decoder(h)
        if lib_size is not None:
            if lib_size.dim() == 1:
                lib_size = lib_size.unsqueeze(1)
            px_rna_scale = px_rna_scale * lib_size
        # shortcut: ZINB NaN from huge mu / exp(rate); loosen if underfits
        px_rna_scale = px_rna_scale.clamp(1e-6, 1e6)
        px_rna_rate = self.px_rna_rate_decoder(h).clamp(-8.0, 8.0)
        px_rna_dropout = self.px_rna_dropout_decoder(h)
        return dict(
            px_rna_scale=px_rna_scale,
            px_rna_rate=px_rna_rate,
            px_rna_dropout=px_rna_dropout,
            h=h,
        )

    def sample_batch(self, n_per_batch: int, **kwargs) -> Tuple[Any, ...]:
        """kwargs absorb ``replace`` for API compatibility with the legacy trainer (unused)."""
        _ = kwargs
        idxA = (np.arange(self._ptrA, self._ptrA + n_per_batch) % self.nA).astype(np.int64)
        self._ptrA = (self._ptrA + n_per_batch) % self.nA
        idxB = (np.arange(self._ptrB, self._ptrB + n_per_batch) % self.nB).astype(np.int64)
        self._ptrB = (self._ptrB + n_per_batch) % self.nB

        def dense_batch(matrix, idx):
            return torch.from_numpy(_to_dense_rowslice(matrix, idx)).float().to(self.device)

        X_A_counts = dense_batch(self.X_A_counts, idxA)
        X_B_counts = dense_batch(self.X_B_counts, idxB)
        X_A_log = dense_batch(self.X_A_log, idxA)
        X_B_log = dense_batch(self.X_B_log, idxB)
        libA = self.libA_global[idxA]
        libB = self.libB_global[idxB]
        coords_A = self.coords_A[idxA]
        coords_B = self.coords_B[idxB]
        t_idx_a = torch.as_tensor(idxA, dtype=torch.long, device=self.device)
        t_idx_b = torch.as_tensor(idxB, dtype=torch.long, device=self.device)
        return (
            X_A_log,
            X_B_log,
            X_A_counts,
            X_B_counts,
            libA,
            libB,
            coords_A,
            coords_B,
            t_idx_a,
            t_idx_b,
        )

    def _legacy_counterfactual_loss(
        self,
        XAA: torch.Tensor,
        XAB: torch.Tensor,
        XBB: torch.Tensor,
        XBA: torch.Tensor,
        XA_real: torch.Tensor,
        XB_real: torch.Tensor,
        libA: torch.Tensor,
        libB: torch.Tensor,
    ) -> torch.Tensor:
        ts = self.cfg.counterfactual_target_sum
        XAA_log = torch.log1p((XAA / (libA + 1e-8)) * ts)
        XAB_log = torch.log1p((XAB / (libA + 1e-8)) * ts)
        XBB_log = torch.log1p((XBB / (libB + 1e-8)) * ts)
        XBA_log = torch.log1p((XBA / (libB + 1e-8)) * ts)
        d_pred_AB = XAB_log - XAA_log
        d_pred_BA = XBA_log - XBB_log
        d_real_AB = XB_real - XA_real
        d_real_BA = XA_real - XB_real
        cos_ab = F.cosine_similarity(d_pred_AB, d_real_AB, dim=-1).mean()
        cos_ba = F.cosine_similarity(d_pred_BA, d_real_BA, dim=-1).mean()
        loss_pattern = 1 - 0.5 * (cos_ab + cos_ba)
        loss_mag = 0.5 * (F.mse_loss(d_pred_AB, d_real_AB) + F.mse_loss(d_pred_BA, d_real_BA))
        return self.cfg.cf_alpha * loss_pattern + self.cfg.cf_beta * loss_mag

    def _spatial_prototype_counterfactual_loss(
        self,
        idx_a: torch.Tensor,
        idx_b: torch.Tensor,
    ) -> torch.Tensor:
        assert self.spatial_cf_ctx is not None
        ctx = self.spatial_cf_ctx

        all_idx_a = expand_indices_with_neighbors(idx_a, ctx.knn_idx_a)
        all_idx_b = expand_indices_with_neighbors(idx_b, ctx.knn_idx_b)

        def _expand(which: str, all_idx: torch.Tensor):
            matrix_log = self.X_A_log if which == "A" else self.X_B_log
            matrix_counts = self.X_A_counts if which == "A" else self.X_B_counts
            coords_all = self.coords_A if which == "A" else self.coords_B
            lib_all = self.libA_global if which == "A" else self.libB_global
            idx_np = all_idx.detach().cpu().numpy()
            x_log = torch.from_numpy(_to_dense_rowslice(matrix_log, idx_np)).float().to(self.device)
            x_c = torch.from_numpy(_to_dense_rowslice(matrix_counts, idx_np)).float().to(self.device)
            c = coords_all[all_idx]
            lib = lib_all[all_idx]
            return x_log, x_c, c, lib

        x_a_log, _, c_a, lib_a = _expand("A", all_idx_a)
        x_b_log, _, c_b, lib_b = _expand("B", all_idx_b)

        z_a_exp = self._z_from_q(self._encode_batch(x_a_log, "A"))["z"]
        z_b_exp = self._z_from_q(self._encode_batch(x_b_log, "B"))["z"]

        n_a_exp = z_a_exp.shape[0]
        n_b_exp = z_b_exp.shape[0]
        cond_a_on_a = torch.zeros(n_a_exp, dtype=torch.long, device=self.device)
        cond_b_on_a = torch.ones(n_a_exp, dtype=torch.long, device=self.device)
        cond_b_on_b = torch.ones(n_b_exp, dtype=torch.long, device=self.device)
        cond_a_on_b = torch.zeros(n_b_exp, dtype=torch.long, device=self.device)
        x_aa = self._decode_z(z_a_exp, cond_a_on_a, c_a, lib_a)["px_rna_scale"]
        x_ab = self._decode_z(z_a_exp, cond_b_on_a, c_a, lib_a)["px_rna_scale"]
        x_bb = self._decode_z(z_b_exp, cond_b_on_b, c_b, lib_b)["px_rna_scale"]
        x_ba = self._decode_z(z_b_exp, cond_a_on_b, c_b, lib_b)["px_rna_scale"]

        ts = self.cfg.counterfactual_target_sum
        tau = ctx.prototype_tau
        aa_log = _log_cpm_torch(x_aa, lib_a, ts)
        ab_log = _log_cpm_torch(x_ab, lib_a, ts)
        bb_log = _log_cpm_torch(x_bb, lib_b, ts)
        ba_log = _log_cpm_torch(x_ba, lib_b, ts)
        r_aa_rows = _prototype_distance_descriptor_torch(
            aa_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, ctx.r_mean, ctx.r_std
        )
        r_ab_rows = _prototype_distance_descriptor_torch(
            ab_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, ctx.r_mean, ctx.r_std
        )
        r_bb_rows = _prototype_distance_descriptor_torch(
            bb_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, ctx.r_mean, ctx.r_std
        )
        r_ba_rows = _prototype_distance_descriptor_torch(
            ba_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, ctx.r_mean, ctx.r_std
        )
        q_aa_rows = _soft_assign_torch(
            aa_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, tau
        )
        q_ab_rows = _soft_assign_torch(
            ab_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, tau
        )
        q_bb_rows = _soft_assign_torch(
            bb_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, tau
        )
        q_ba_rows = _soft_assign_torch(
            ba_log, ctx.pca_mean, ctx.pca_components, ctx.prototypes, tau
        )

        log_stats = getattr(self, "_cf_log_once", False)
        if log_stats:
            self._cf_log_once = False

        return spatial_prototype_cf_loss(
            ctx,
            r_aa_rows=r_aa_rows,
            r_ab_rows=r_ab_rows,
            r_bb_rows=r_bb_rows,
            r_ba_rows=r_ba_rows,
            q_aa_rows=q_aa_rows,
            q_ab_rows=q_ab_rows,
            q_bb_rows=q_bb_rows,
            q_ba_rows=q_ba_rows,
            all_idx_a=all_idx_a,
            all_idx_b=all_idx_b,
            idx_a=idx_a,
            idx_b=idx_b,
            n_a=self.nA,
            n_b=self.nB,
            node_weight=self.cfg.cf_node_weight,
            local_weight=self.cfg.cf_local_weight,
            absolute_weight=self.cfg.cf_absolute_weight,
            huber_delta=self.cfg.cf_huber_delta,
            log_stats=log_stats,
        )

    def forward(
        self,
        X_A_log: torch.Tensor,
        X_B_log: torch.Tensor,
        X_A_counts: torch.Tensor,
        X_B_counts: torch.Tensor,
        coords_A: torch.Tensor,
        coords_B: torch.Tensor,
        libA: torch.Tensor,
        libB: torch.Tensor,
        idx_a: Optional[torch.Tensor] = None,
        idx_b: Optional[torch.Tensor] = None,
    ) -> Tuple[Mapping, Mapping, Dict[str, torch.Tensor]]:
        qA = self._encode_batch(X_A_log, "A")
        qB = self._encode_batch(X_B_log, "B")
        joint_A = self._z_from_q(qA)
        joint_B = self._z_from_q(qB)
        z_A, z_B = joint_A["z"], joint_B["z"]
        mu_A, mu_B = joint_A["mu"], joint_B["mu"]
        var_A, var_B = joint_A["var"], joint_B["var"]
        n = z_A.shape[0]
        cond_A = torch.zeros(n, dtype=torch.long, device=self.device)
        cond_B = torch.ones(n, dtype=torch.long, device=self.device)

        shared = bool(getattr(self, "_shared_z_decode", False))
        if shared:
            if idx_a is None or idx_b is None:
                raise ValueError("shared_z_decode requires idx_a and idx_b from sample_batch.")
            m_ab = self.match_a_to_b[idx_a]
            m_ba = self.match_b_to_a[idx_b]
            mu_B_m = self._z_from_q(self._encode_batch(self._rows(self.X_B_log, m_ab), "B"))["mu"]
            mu_A_m = self._z_from_q(self._encode_batch(self._rows(self.X_A_log, m_ba), "A"))["mu"]
            # Same construction as fit_oracle: condition must carry spatial differences.
            g_a, g_b = self._shared_gate(idx_a, idx_b)
            wa, wb = self._batch_pair_weights(idx_a, idx_b)
            z_share_A = mu_A + 0.5 * g_a * (mu_B_m - mu_A)
            z_share_B = mu_B + 0.5 * g_b * (mu_A_m - mu_B)
            lib_b_m = self.libB_global[m_ab]
            lib_a_m = self.libA_global[m_ba]
            outA = self._decode_z(z_share_A, cond_A, coords_A, libA)
            outAB = self._decode_z(z_share_A, cond_B, coords_A, lib_b_m)
            outB = self._decode_z(z_share_B, cond_B, coords_B, libB)
            outBA = self._decode_z(z_share_B, cond_A, coords_B, lib_a_m)
            XAA, XAB = outA["px_rna_scale"], outAB["px_rna_scale"]
            XBB, XBA = outB["px_rna_scale"], outBA["px_rna_scale"]
            cross_A = zinb_reconstruction_loss(
                self._rows(self.X_B_counts, m_ab),
                mu=outAB["px_rna_scale"],
                theta=outAB["px_rna_rate"].exp(),
                gate_logits=outAB["px_rna_dropout"],
                reduction="mean",
            )
            cross_B = zinb_reconstruction_loss(
                self._rows(self.X_A_counts, m_ba),
                mu=outBA["px_rna_scale"],
                theta=outBA["px_rna_rate"].exp(),
                gate_logits=outBA["px_rna_dropout"],
                reduction="mean",
            )
            cross_A = self._weighted_rows(cross_A, wa)
            cross_B = self._weighted_rows(cross_B, wb)
            align = 0.5 * (
                self._weighted_rows(self._row_mse(mu_A, mu_B_m), wa).mean()
                + self._weighted_rows(self._row_mse(mu_B, mu_A_m), wb).mean()
            )
            z_all = torch.cat([mu_A, mu_B], dim=0)
            labels = torch.cat(
                [
                    torch.zeros(mu_A.shape[0], device=self.device),
                    torch.ones(mu_B.shape[0], device=self.device),
                ]
            )
            logits = self.cond_classifier(_GradReverse.apply(z_all)).squeeze(-1)
            cond_adv = F.binary_cross_entropy_with_logits(logits, labels)
            cond_acc = ((logits > 0).float() == labels).float().mean()
        else:
            outA = self._decode_z(z_A, cond_A, coords_A, libA)
            outB = self._decode_z(z_B, cond_B, coords_B, libB)
            outAB = self._decode_z(z_A, cond_B, coords_A, libA)
            outBA = self._decode_z(z_B, cond_A, coords_B, libB)
            XAA, XAB = outA["px_rna_scale"], outAB["px_rna_scale"]
            XBB, XBA = outB["px_rna_scale"], outBA["px_rna_scale"]

        if self.cfg.cf_loss_type == "spatial_prototype":
            if idx_a is None or idx_b is None:
                raise ValueError("spatial_prototype CF requires idx_a and idx_b from sample_batch.")
            cf = self._spatial_prototype_counterfactual_loss(idx_a, idx_b)
        else:
            cf = self._legacy_counterfactual_loss(
                XAA, XAB, XBB, XBA, X_A_log, X_B_log, libA, libB
            )
        recon_A = zinb_reconstruction_loss(
            X_A_counts,
            mu=outA["px_rna_scale"],
            theta=outA["px_rna_rate"].exp(),
            gate_logits=outA["px_rna_dropout"],
            reduction="mean",
        )
        recon_B = zinb_reconstruction_loss(
            X_B_counts,
            mu=outB["px_rna_scale"],
            theta=outB["px_rna_rate"].exp(),
            gate_logits=outB["px_rna_dropout"],
            reduction="mean",
        )

        fb = self.cfg.free_bits
        kld_A = torch.clamp(
            torch.distributions.kl_divergence(
                Normal(mu_A, var_A.sqrt()), Normal(torch.zeros_like(mu_A), torch.ones_like(var_A))
            ),
            min=fb,
        ).sum(dim=1)
        kld_B = torch.clamp(
            torch.distributions.kl_divergence(
                Normal(mu_B, var_B.sqrt()), Normal(torch.zeros_like(mu_B), torch.ones_like(var_B))
            ),
            min=fb,
        ).sum(dim=1)
        kld = 0.5 * (kld_A + kld_B)

        losses = {
            "recon_A": recon_A,
            "recon_B": recon_B,
            "kld": kld,
            "counterfactual": cf,
        }
        if shared:
            losses.update(
                {
                    "cross_A": cross_A,
                    "cross_B": cross_B,
                    "align": align,
                    "cond_adv": cond_adv,
                    "cond_acc": cond_acc.detach(),
                }
            )
        elif idx_a is not None and idx_b is not None:
            losses.update(
                self._cross_and_align_losses(
                    outAB, outBA, mu_A, mu_B, z_A, z_B, libA, libB, idx_a, idx_b
                )
            )
        return joint_A, joint_B, losses

    def _set_seed(self, seed: Optional[int]) -> None:
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _weights_step(self, epoch: int, tc: TrainingConfig) -> Tuple[float, float]:
        if epoch < tc.kl_warmup_epochs:
            kl_w = tc.kl_weight * epoch / max(tc.kl_warmup_epochs, 1)
        else:
            kl_w = tc.kl_weight
        cf_w = tc.cf_pre_weight if epoch < tc.cf_start_epoch else tc.counterfactual_weight
        return kl_w, cf_w

    def _weights_ramp(self, epoch: int, tc: TrainingConfig) -> float:
        if tc.n_epochs_kl_warmup > 0 and epoch <= tc.n_epochs_kl_warmup:
            p = epoch / tc.n_epochs_kl_warmup
            return tc.kl_weight * (1 - math.cos(p * math.pi / 2))
        return tc.kl_weight

    def fit(self, training: Optional[TrainingConfig] = None) -> Dict[str, List[float]]:
        """
        Unified training loop. Use ``TrainingConfig.schedule`` to select STEP (Fig. 3) vs RAMP (DLPFC sim).
        """
        tc = training or TrainingConfig()
        self._set_seed(tc.seed)
        self.to(self.device)
        self._shared_z_decode = bool(tc.shared_z_decode)

        opt = torch.optim.AdamW(self.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            factor=tc.scheduler_factor,
            patience=tc.scheduler_patience,
        )

        history: Dict[str, List[float]] = {
            "epoch_recon_A": [],
            "epoch_recon_B": [],
            "epoch_kld": [],
            "epoch_counterfactual": [],
            "epoch_cross": [],
            "epoch_align": [],
            "epoch_cond_adv": [],
            "epoch_cond_acc": [],
            "epoch_total": [],
        }

        n_samples = min(self.nA, self.nB)
        steps = (n_samples + tc.n_per_batch - 1) // tc.n_per_batch

        for epoch in range(1, tc.max_epoch + 1):
            self.train()
            if tc.schedule == TrainingSchedule.STEP:
                kl_w, cf_w = self._weights_step(epoch, tc)
            else:
                kl_w = self._weights_ramp(epoch, tc)
                cf_w = tc.counterfactual_weight

            sums = {
                "recon_A": 0.0,
                "recon_B": 0.0,
                "kld": 0.0,
                "counterfactual": 0.0,
                "cross": 0.0,
                "align": 0.0,
                "cond_adv": 0.0,
                "cond_acc": 0.0,
                "total": 0.0,
            }
            n_batches = 0

            pbar = tqdm(range(steps), desc=f"Epoch {epoch}/{tc.max_epoch}", disable=not tc.verbose)
            for _ in pbar:
                pack = self.sample_batch(tc.n_per_batch, replace=tc.replace_sampling)
                X_A_log, X_B_log, X_A_c, X_B_c, libA, libB, cA, cB, idx_a, idx_b = pack

                _, _, losses = self.forward(
                    X_A_log,
                    X_B_log,
                    X_A_c,
                    X_B_c,
                    cA,
                    cB,
                    libA,
                    libB,
                    idx_a=idx_a,
                    idx_b=idx_b,
                )

                ra = losses["recon_A"].mean()
                rb = losses["recon_B"].mean()
                kld = losses["kld"].mean()
                cf = losses["counterfactual"].mean()
                if tc.counterfactual_clamp_max is not None:
                    cf = torch.clamp(cf, max=tc.counterfactual_clamp_max)

                cross = 0.5 * (losses["cross_A"].mean() + losses["cross_B"].mean())
                align = losses["align"]
                cond_adv = losses["cond_adv"]

                total = (
                    tc.recon_w * (ra + rb)
                    + kl_w * kld
                    + cf_w * cf
                    + tc.cross_recon_weight * cross
                    + tc.latent_align_weight * align
                    + tc.cond_adv_weight * cond_adv
                )

                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), tc.grad_clip_norm)
                opt.step()

                bs = X_A_log.size(0)
                sums["recon_A"] += ra.item() * bs
                sums["recon_B"] += rb.item() * bs
                sums["kld"] += kld.item() * bs
                sums["counterfactual"] += cf.item() * bs
                sums["cross"] += cross.item() * bs
                sums["align"] += align.item() * bs
                sums["cond_adv"] += cond_adv.item() * bs
                sums["cond_acc"] += losses["cond_acc"].item() * bs
                sums["total"] += total.item() * bs
                n_batches += bs

                pbar.set_postfix(
                    total=f"{sums['total'] / n_batches:.3f}",
                    recon_A=f"{ra:.3f}",
                    recon_B=f"{rb:.3f}",
                    kl_w=f"{kl_w:.3f}",
                    kld=f"{kld:.3f}",
                    cf_w=f"{cf_w:.3g}",
                    counterfactual=f"{cf:.3f}",
                    cross=f"{cross:.3f}",
                    align=f"{align:.4f}",
                    cond_acc=f"{losses['cond_acc']:.2f}",
                )

            avg_total = sums["total"] / n_batches
            sched.step(avg_total)
            history["epoch_recon_A"].append(sums["recon_A"] / n_batches)
            history["epoch_recon_B"].append(sums["recon_B"] / n_batches)
            history["epoch_kld"].append(sums["kld"] / n_batches)
            history["epoch_counterfactual"].append(sums["counterfactual"] / n_batches)
            history["epoch_cross"].append(sums["cross"] / n_batches)
            history["epoch_align"].append(sums["align"] / n_batches)
            history["epoch_cond_adv"].append(sums["cond_adv"] / n_batches)
            history["epoch_cond_acc"].append(sums["cond_acc"] / n_batches)
            history["epoch_total"].append(avg_total)

        self.trained_state_dict = deepcopy(self.state_dict())
        return history

    def _encoder_parameter_modules(self) -> List[nn.Module]:
        mods: List[nn.Module] = [self.encoder_A, self.z_mean_fc, self.z_var_fc]
        if self.encoder_B is not self.encoder_A:
            mods.append(self.encoder_B)
        return mods

    def _set_encoder_trainable(self, trainable: bool) -> None:
        for mod in self._encoder_parameter_modules():
            for p in mod.parameters():
                p.requires_grad = trainable

    def _decoder_parameters(self):
        for p in self.parameters():
            if p.requires_grad:
                yield p

    @torch.no_grad()
    def _encode_mu(self, X_log: torch.Tensor, which: str) -> torch.Tensor:
        return self._z_from_q(self._encode_batch(X_log, which))["mu"]

    def _oracle_batch_losses(
        self,
        X_A_log: torch.Tensor,
        X_B_log: torch.Tensor,
        X_A_counts: torch.Tensor,
        X_B_counts: torch.Tensor,
        coords_A: torch.Tensor,
        coords_B: torch.Tensor,
        libA: torch.Tensor,
        libB: torch.Tensor,
        idx_a: torch.Tensor,
        idx_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Shared-z decoder losses. Encoder is stop-grad; only decoder path is trained."""
        m_ab = self.match_a_to_b[idx_a]
        m_ba = self.match_b_to_a[idx_b]
        with torch.no_grad():
            mu_A = self._encode_mu(X_A_log, "A")
            mu_B = self._encode_mu(X_B_log, "B")
            mu_B_m = self._encode_mu(self._rows(self.X_B_log, m_ab), "B")
            mu_A_m = self._encode_mu(self._rows(self.X_A_log, m_ba), "A")
            g_a, g_b = self._shared_gate(idx_a, idx_b)
            z_A = mu_A + 0.5 * g_a * (mu_B_m - mu_A)
            z_B = mu_B + 0.5 * g_b * (mu_A_m - mu_B)

        n = z_A.shape[0]
        cond_A = torch.zeros(n, dtype=torch.long, device=self.device)
        cond_B = torch.ones(n, dtype=torch.long, device=self.device)
        lib_b_m = self.libB_global[m_ab]
        lib_a_m = self.libA_global[m_ba]

        out_AA = self._decode_z(z_A, cond_A, coords_A, libA)
        out_AB = self._decode_z(z_A, cond_B, coords_A, lib_b_m)
        out_BB = self._decode_z(z_B, cond_B, coords_B, libB)
        out_BA = self._decode_z(z_B, cond_A, coords_B, lib_a_m)

        recon_A = zinb_reconstruction_loss(
            X_A_counts,
            mu=out_AA["px_rna_scale"],
            theta=out_AA["px_rna_rate"].exp(),
            gate_logits=out_AA["px_rna_dropout"],
            reduction="mean",
        )
        recon_B = zinb_reconstruction_loss(
            X_B_counts,
            mu=out_BB["px_rna_scale"],
            theta=out_BB["px_rna_rate"].exp(),
            gate_logits=out_BB["px_rna_dropout"],
            reduction="mean",
        )
        cross_A = zinb_reconstruction_loss(
            self._rows(self.X_B_counts, m_ab),
            mu=out_AB["px_rna_scale"],
            theta=out_AB["px_rna_rate"].exp(),
            gate_logits=out_AB["px_rna_dropout"],
            reduction="mean",
        )
        cross_B = zinb_reconstruction_loss(
            self._rows(self.X_A_counts, m_ba),
            mu=out_BA["px_rna_scale"],
            theta=out_BA["px_rna_rate"].exp(),
            gate_logits=out_BA["px_rna_dropout"],
            reduction="mean",
        )
        wa, wb = self._batch_pair_weights(idx_a, idx_b)
        return {
            "recon_A": recon_A,
            "recon_B": recon_B,
            "cross_A": self._weighted_rows(cross_A, wa),
            "cross_B": self._weighted_rows(cross_B, wb),
        }

    def fit_oracle(
        self,
        training: Optional[TrainingConfig] = None,
        *,
        encoder_warmup_epochs: int = 20,
        oracle_epochs: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """
        Diagnostic training: freeze a shared latent and ask whether the decoder can
        implement condition × spatial rewiring.

        1. Optional encoder warmup with self-reconstruction only.
        2. Freeze encoder; set ``z = stopgrad(0.5 * (mu_self + mu_matched))``.
        3. Train only the decoder pathway with self-recon + cross-recon.

        Evaluate with :meth:`get_oracle_condition_maps`, not :meth:`get_all_predictions`.
        """
        tc = training or TrainingConfig()
        self._set_seed(tc.seed)
        self.to(self.device)
        history: Dict[str, List[float]] = {
            "phase": [],
            "epoch_recon_A": [],
            "epoch_recon_B": [],
            "epoch_cross": [],
            "epoch_total": [],
        }
        n_samples = min(self.nA, self.nB)
        steps = (n_samples + tc.n_per_batch - 1) // tc.n_per_batch
        cross_w = tc.cross_recon_weight if tc.cross_recon_weight > 0 else 1.0

        if encoder_warmup_epochs > 0:
            self._set_encoder_trainable(True)
            opt = torch.optim.AdamW(self.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
            for epoch in range(1, encoder_warmup_epochs + 1):
                self.train()
                sums = {"recon_A": 0.0, "recon_B": 0.0, "cross": 0.0, "total": 0.0}
                n_batches = 0
                pbar = tqdm(
                    range(steps),
                    desc=f"Oracle warmup {epoch}/{encoder_warmup_epochs}",
                    disable=not tc.verbose,
                )
                for _ in pbar:
                    pack = self.sample_batch(tc.n_per_batch, replace=tc.replace_sampling)
                    X_A_log, X_B_log, X_A_c, X_B_c, libA, libB, cA, cB, idx_a, idx_b = pack
                    _, _, losses = self.forward(
                        X_A_log, X_B_log, X_A_c, X_B_c, cA, cB, libA, libB, idx_a=idx_a, idx_b=idx_b
                    )
                    ra = losses["recon_A"].mean()
                    rb = losses["recon_B"].mean()
                    total = tc.recon_w * (ra + rb)
                    if not torch.isfinite(total):
                        opt.zero_grad(set_to_none=True)
                        continue
                    opt.zero_grad(set_to_none=True)
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), tc.grad_clip_norm)
                    opt.step()
                    bs = X_A_log.size(0)
                    sums["recon_A"] += ra.item() * bs
                    sums["recon_B"] += rb.item() * bs
                    sums["total"] += total.item() * bs
                    n_batches += bs
                    pbar.set_postfix(
                        recon_A=f"{ra:.3f}",
                        recon_B=f"{rb:.3f}",
                        total=f"{sums['total'] / n_batches:.3f}",
                    )
                history["phase"].append("warmup")
                history["epoch_recon_A"].append(sums["recon_A"] / n_batches)
                history["epoch_recon_B"].append(sums["recon_B"] / n_batches)
                history["epoch_cross"].append(0.0)
                history["epoch_total"].append(sums["total"] / n_batches)

        self._set_encoder_trainable(False)
        n_oracle = oracle_epochs if oracle_epochs is not None else tc.max_epoch
        opt = torch.optim.AdamW(self._decoder_parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        for epoch in range(1, n_oracle + 1):
            self.train()
            for mod in self._encoder_parameter_modules():
                mod.eval()
            sums = {"recon_A": 0.0, "recon_B": 0.0, "cross": 0.0, "total": 0.0}
            n_batches = 0
            pbar = tqdm(
                range(steps),
                desc=f"Oracle decoder {epoch}/{n_oracle}",
                disable=not tc.verbose,
            )
            for _ in pbar:
                pack = self.sample_batch(tc.n_per_batch, replace=tc.replace_sampling)
                X_A_log, X_B_log, X_A_c, X_B_c, libA, libB, cA, cB, idx_a, idx_b = pack
                losses = self._oracle_batch_losses(
                    X_A_log, X_B_log, X_A_c, X_B_c, cA, cB, libA, libB, idx_a, idx_b
                )
                ra = losses["recon_A"].mean()
                rb = losses["recon_B"].mean()
                cross = 0.5 * (losses["cross_A"].mean() + losses["cross_B"].mean())
                total = tc.recon_w * (ra + rb) + cross_w * cross
                if not torch.isfinite(total):
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(list(self._decoder_parameters()), tc.grad_clip_norm)
                opt.step()
                bs = X_A_log.size(0)
                sums["recon_A"] += ra.item() * bs
                sums["recon_B"] += rb.item() * bs
                sums["cross"] += cross.item() * bs
                sums["total"] += total.item() * bs
                n_batches += bs
                pbar.set_postfix(
                    recon_A=f"{ra:.3f}",
                    recon_B=f"{rb:.3f}",
                    cross=f"{cross:.3f}",
                    total=f"{sums['total'] / n_batches:.3f}",
                )
            history["phase"].append("oracle")
            history["epoch_recon_A"].append(sums["recon_A"] / n_batches)
            history["epoch_recon_B"].append(sums["recon_B"] / n_batches)
            history["epoch_cross"].append(sums["cross"] / n_batches)
            history["epoch_total"].append(sums["total"] / n_batches)

        self._set_encoder_trainable(True)
        self.trained_state_dict = deepcopy(self.state_dict())
        return history

    def _decoder_modules(self) -> List[nn.Module]:
        return [
            self.cond_emb,
            self.pos_backbone,
            self.film_generator,
            self.decoder_backbone,
            self.px_rna_scale_decoder,
            self.px_rna_rate_decoder,
            self.px_rna_dropout_decoder,
        ]

    def _set_decoder_trainable(self, trainable: bool) -> None:
        for mod in self._decoder_modules():
            for p in mod.parameters():
                p.requires_grad = trainable

    def _encoder_parameters(self):
        for mod in self._encoder_parameter_modules():
            for p in mod.parameters():
                if p.requires_grad:
                    yield p
        for p in self.cond_classifier.parameters():
            if p.requires_grad:
                yield p

    def _single_slice_batch_losses(
        self,
        X_A_log: torch.Tensor,
        X_B_log: torch.Tensor,
        X_A_counts: torch.Tensor,
        X_B_counts: torch.Tensor,
        coords_A: torch.Tensor,
        coords_B: torch.Tensor,
        libA: torch.Tensor,
        libB: torch.Tensor,
        idx_a: torch.Tensor,
        idx_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Single-slice z into a frozen decoder: what save_condition_maps evaluates."""
        m_ab = self.match_a_to_b[idx_a]
        m_ba = self.match_b_to_a[idx_b]
        joint_A = self._z_from_q(self._encode_batch(X_A_log, "A"))
        joint_B = self._z_from_q(self._encode_batch(X_B_log, "B"))
        mu_A, mu_B = joint_A["mu"], joint_B["mu"]
        var_A, var_B = joint_A["var"], joint_B["var"]
        mu_B_m = self._z_from_q(self._encode_batch(self._rows(self.X_B_log, m_ab), "B"))["mu"]
        mu_A_m = self._z_from_q(self._encode_batch(self._rows(self.X_A_log, m_ba), "A"))["mu"]

        n = mu_A.shape[0]
        cond_A = torch.zeros(n, dtype=torch.long, device=self.device)
        cond_B = torch.ones(n, dtype=torch.long, device=self.device)
        lib_b_m = self.libB_global[m_ab]
        lib_a_m = self.libA_global[m_ba]

        out_AA = self._decode_z(mu_A, cond_A, coords_A, libA)
        out_AB = self._decode_z(mu_A, cond_B, coords_A, lib_b_m)
        out_BB = self._decode_z(mu_B, cond_B, coords_B, libB)
        out_BA = self._decode_z(mu_B, cond_A, coords_B, lib_a_m)

        recon_A = zinb_reconstruction_loss(
            X_A_counts,
            mu=out_AA["px_rna_scale"],
            theta=out_AA["px_rna_rate"].exp(),
            gate_logits=out_AA["px_rna_dropout"],
            reduction="mean",
        )
        recon_B = zinb_reconstruction_loss(
            X_B_counts,
            mu=out_BB["px_rna_scale"],
            theta=out_BB["px_rna_rate"].exp(),
            gate_logits=out_BB["px_rna_dropout"],
            reduction="mean",
        )
        cross_A = zinb_reconstruction_loss(
            self._rows(self.X_B_counts, m_ab),
            mu=out_AB["px_rna_scale"],
            theta=out_AB["px_rna_rate"].exp(),
            gate_logits=out_AB["px_rna_dropout"],
            reduction="mean",
        )
        cross_B = zinb_reconstruction_loss(
            self._rows(self.X_A_counts, m_ba),
            mu=out_BA["px_rna_scale"],
            theta=out_BA["px_rna_rate"].exp(),
            gate_logits=out_BA["px_rna_dropout"],
            reduction="mean",
        )
        wa, wb = self._batch_pair_weights(idx_a, idx_b)
        cross_A = self._weighted_rows(cross_A, wa)
        cross_B = self._weighted_rows(cross_B, wb)
        align = 0.5 * (
            self._weighted_rows(self._row_mse(mu_A, mu_B_m.detach()), wa).mean()
            + self._weighted_rows(self._row_mse(mu_B, mu_A_m.detach()), wb).mean()
        )
        # Soft pull toward the oracle shared representation without requiring mu_A == mu_B.
        g_a, g_b = self._shared_gate(idx_a, idx_b)
        share_A = mu_A.detach() + 0.5 * g_a * (mu_B_m.detach() - mu_A.detach())
        share_B = mu_B.detach() + 0.5 * g_b * (mu_A_m.detach() - mu_B.detach())
        distill = 0.5 * (
            self._weighted_rows(self._row_mse(mu_A, share_A), wa).mean()
            + self._weighted_rows(self._row_mse(mu_B, share_B), wb).mean()
        )

        z_all = torch.cat([mu_A, mu_B], dim=0)
        labels = torch.cat(
            [
                torch.zeros(mu_A.shape[0], device=self.device),
                torch.ones(mu_B.shape[0], device=self.device),
            ]
        )
        logits = self.cond_classifier(_GradReverse.apply(z_all)).squeeze(-1)
        cond_adv = F.binary_cross_entropy_with_logits(logits, labels)
        cond_acc = ((logits > 0).float() == labels).float().mean()

        fb = self.cfg.free_bits
        kld = 0.5 * (
            torch.clamp(
                torch.distributions.kl_divergence(
                    Normal(mu_A, var_A.sqrt()), Normal(torch.zeros_like(mu_A), torch.ones_like(var_A))
                ),
                min=fb,
            ).sum(dim=1).mean()
            + torch.clamp(
                torch.distributions.kl_divergence(
                    Normal(mu_B, var_B.sqrt()), Normal(torch.zeros_like(mu_B), torch.ones_like(var_B))
                ),
                min=fb,
            ).sum(dim=1).mean()
        )
        return {
            "recon_A": recon_A,
            "recon_B": recon_B,
            "cross_A": cross_A,
            "cross_B": cross_B,
            "align": align,
            "distill": distill,
            "cond_adv": cond_adv,
            "cond_acc": cond_acc.detach(),
            "kld": kld,
        }

    def fit_oracle_then_encoder(
        self,
        training: Optional[TrainingConfig] = None,
        *,
        encoder_warmup_epochs: int = 20,
        oracle_epochs: int = 80,
        encoder_epochs: int = 80,
    ) -> Dict[str, List[float]]:
        """
        Two-phase training that transfers the oracle decoder to single-slice inference.

        Phase 1: ``fit_oracle`` (freeze encoder, shared-z decoder).
        Phase 2: freeze decoder; train encoder so that single-slice ``mu`` supports
        both self-recon and cross-recon through that frozen decoder.
        """
        tc = training or TrainingConfig()
        history = self.fit_oracle(
            tc,
            encoder_warmup_epochs=encoder_warmup_epochs,
            oracle_epochs=oracle_epochs,
        )
        for k in ("epoch_align", "epoch_cond_adv", "epoch_cond_acc", "epoch_distill", "epoch_kld"):
            history.setdefault(k, [0.0] * len(history["phase"]))

        self._set_encoder_trainable(True)
        self._set_decoder_trainable(False)
        for p in self.cond_classifier.parameters():
            p.requires_grad = True

        cross_w = tc.cross_recon_weight if tc.cross_recon_weight > 0 else 1.0
        align_w = tc.latent_align_weight if tc.latent_align_weight > 0 else 1.0
        adv_w = tc.cond_adv_weight if tc.cond_adv_weight > 0 else 0.1
        distill_w = 1.0
        kl_w = tc.kl_weight

        opt = torch.optim.AdamW(self._encoder_parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        n_samples = min(self.nA, self.nB)
        steps = (n_samples + tc.n_per_batch - 1) // tc.n_per_batch

        for epoch in range(1, encoder_epochs + 1):
            self.train()
            for mod in self._decoder_modules():
                mod.eval()
            sums = {
                "recon_A": 0.0,
                "recon_B": 0.0,
                "cross": 0.0,
                "align": 0.0,
                "distill": 0.0,
                "cond_adv": 0.0,
                "cond_acc": 0.0,
                "kld": 0.0,
                "total": 0.0,
            }
            n_batches = 0
            pbar = tqdm(
                range(steps),
                desc=f"Encoder finetune {epoch}/{encoder_epochs}",
                disable=not tc.verbose,
            )
            for _ in pbar:
                pack = self.sample_batch(tc.n_per_batch, replace=tc.replace_sampling)
                X_A_log, X_B_log, X_A_c, X_B_c, libA, libB, cA, cB, idx_a, idx_b = pack
                losses = self._single_slice_batch_losses(
                    X_A_log, X_B_log, X_A_c, X_B_c, cA, cB, libA, libB, idx_a, idx_b
                )
                ra = losses["recon_A"].mean()
                rb = losses["recon_B"].mean()
                cross = 0.5 * (losses["cross_A"].mean() + losses["cross_B"].mean())
                total = (
                    tc.recon_w * (ra + rb)
                    + cross_w * cross
                    + align_w * losses["align"]
                    + distill_w * losses["distill"]
                    + adv_w * losses["cond_adv"]
                    + kl_w * losses["kld"]
                )
                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(list(self._encoder_parameters()), tc.grad_clip_norm)
                opt.step()
                bs = X_A_log.size(0)
                sums["recon_A"] += ra.item() * bs
                sums["recon_B"] += rb.item() * bs
                sums["cross"] += cross.item() * bs
                sums["align"] += losses["align"].item() * bs
                sums["distill"] += losses["distill"].item() * bs
                sums["cond_adv"] += losses["cond_adv"].item() * bs
                sums["cond_acc"] += losses["cond_acc"].item() * bs
                sums["kld"] += losses["kld"].item() * bs
                sums["total"] += total.item() * bs
                n_batches += bs
                pbar.set_postfix(
                    recon_A=f"{ra:.3f}",
                    cross=f"{cross:.3f}",
                    align=f"{losses['align']:.4f}",
                    distill=f"{losses['distill']:.4f}",
                    cond_acc=f"{losses['cond_acc']:.2f}",
                    total=f"{sums['total'] / n_batches:.3f}",
                )
            history["phase"].append("encoder")
            history["epoch_recon_A"].append(sums["recon_A"] / n_batches)
            history["epoch_recon_B"].append(sums["recon_B"] / n_batches)
            history["epoch_cross"].append(sums["cross"] / n_batches)
            history["epoch_align"].append(sums["align"] / n_batches)
            history["epoch_distill"].append(sums["distill"] / n_batches)
            history["epoch_cond_adv"].append(sums["cond_adv"] / n_batches)
            history["epoch_cond_acc"].append(sums["cond_acc"] / n_batches)
            history["epoch_kld"].append(sums["kld"] / n_batches)
            history["epoch_total"].append(sums["total"] / n_batches)

        self._set_encoder_trainable(True)
        self._set_decoder_trainable(True)
        self.trained_state_dict = deepcopy(self.state_dict())
        return history

    @torch.no_grad()
    def get_oracle_condition_maps(
        self,
        adata_A: ad.AnnData,
        adata_B: ad.AnnData,
        *,
        batch_size: int = 1024,
    ) -> Dict[str, np.ndarray]:
        """Decode with shared z = 0.5*(mu_A + mu_B_matched). Returns AA, AB, BB, BA."""
        self.eval()
        device = next(self.parameters()).device

        def _lib(adata):
            if "library_size" in adata.obs:
                return np.asarray(adata.obs["library_size"], dtype=np.float32).ravel()
            c = adata.layers["count"]
            return np.asarray(c.sum(axis=1)).ravel().astype(np.float32)

        x_a = adata_A.layers["log_norm"]
        x_b = adata_B.layers["log_norm"]
        coords_a = np.asarray(adata_A.obsm["spatial"], dtype=np.float32)
        coords_b = np.asarray(adata_B.obsm["spatial"], dtype=np.float32)
        lib_a = _lib(adata_A)
        lib_b = _lib(adata_B)
        aa, ab, bb, ba = [], [], [], []

        for i in range(0, self.nA, batch_size):
            stop = min(i + batch_size, self.nA)
            idx = torch.arange(i, stop, device=device)
            m = self.match_a_to_b[idx]
            xt_a = torch.as_tensor(_to_dense_rowslice(x_a, np.arange(i, stop)), dtype=torch.float32, device=device)
            xt_b = self._rows(x_b, m)
            z = 0.5 * (self._encode_mu(xt_a, "A") + self._encode_mu(xt_b, "B"))
            ct = torch.as_tensor(coords_a[i:stop], dtype=torch.float32, device=device)
            lt_a = torch.as_tensor(lib_a[i:stop], dtype=torch.float32, device=device).unsqueeze(1)
            lt_b = self.libB_global[m]
            n = z.shape[0]
            c0 = torch.zeros(n, dtype=torch.long, device=device)
            c1 = torch.ones(n, dtype=torch.long, device=device)
            aa.append(self._decode_z(z, c0, ct, lt_a)["px_rna_scale"].cpu().numpy())
            ab.append(self._decode_z(z, c1, ct, lt_b)["px_rna_scale"].cpu().numpy())

        for i in range(0, self.nB, batch_size):
            stop = min(i + batch_size, self.nB)
            idx = torch.arange(i, stop, device=device)
            m = self.match_b_to_a[idx]
            xt_b = torch.as_tensor(_to_dense_rowslice(x_b, np.arange(i, stop)), dtype=torch.float32, device=device)
            xt_a = self._rows(x_a, m)
            z = 0.5 * (self._encode_mu(xt_b, "B") + self._encode_mu(xt_a, "A"))
            ct = torch.as_tensor(coords_b[i:stop], dtype=torch.float32, device=device)
            lt_b = torch.as_tensor(lib_b[i:stop], dtype=torch.float32, device=device).unsqueeze(1)
            lt_a = self.libA_global[m]
            n = z.shape[0]
            c0 = torch.zeros(n, dtype=torch.long, device=device)
            c1 = torch.ones(n, dtype=torch.long, device=device)
            bb.append(self._decode_z(z, c1, ct, lt_b)["px_rna_scale"].cpu().numpy())
            ba.append(self._decode_z(z, c0, ct, lt_a)["px_rna_scale"].cpu().numpy())

        return {
            "AA": np.concatenate(aa, axis=0),
            "AB": np.concatenate(ab, axis=0),
            "BB": np.concatenate(bb, axis=0),
            "BA": np.concatenate(ba, axis=0),
        }

    @torch.no_grad()
    def get_all_predictions(
        self,
        adata: ad.AnnData,
        *,
        which_enc: str = "A",
        batch_size: int = 1024,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.eval()
        device = next(self.parameters()).device
        x_data = adata.layers["log_norm"]
        coords = adata.obsm["spatial"]
        if "library_size" in adata.obs:
            lib_size = np.asarray(adata.obs["library_size"]).ravel()
        else:
            c = adata.layers["count"]
            lib_size = np.asarray(c.sum(axis=1)).ravel()

        reals, cfs = [], []
        for i in range(0, x_data.shape[0], batch_size):
            stop = min(i + batch_size, x_data.shape[0])
            sub_x = _to_dense_rowslice(x_data, np.arange(i, stop))
            sub_coords = np.asarray(coords[i:stop], dtype=np.float32)
            xt = torch.as_tensor(sub_x, dtype=torch.float32, device=device)
            ct = torch.as_tensor(sub_coords, dtype=torch.float32, device=device)
            lt = torch.as_tensor(lib_size[i:stop], dtype=torch.float32, device=device).unsqueeze(1)

            enc = self.encoder_A if which_enc == "A" else self.encoder_B
            z = self._z_from_q(enc(xt))["mu"]
            n = z.shape[0]
            c0 = torch.zeros(n, dtype=torch.long, device=device)
            c1 = torch.ones(n, dtype=torch.long, device=device)
            r_A = self._decode_z(z, c0, ct, lt)["px_rna_scale"]
            r_B = self._decode_z(z, c1, ct, lt)["px_rna_scale"]
            reals.append(r_A.cpu().numpy())
            cfs.append(r_B.cpu().numpy())

        return np.concatenate(reals, axis=0), np.concatenate(cfs, axis=0)

    def compute_drift_score(
        self,
        adata_A: ad.AnnData,
        adata_B: ad.AnnData,
        **kwargs: Any,
    ):
        """See :func:`counterfactual_spatial_cvae.drift_score.compute_drift_score_v6`."""
        from .drift_score import compute_drift_score as _fn

        return _fn(adata_A, adata_B, self, **kwargs)
