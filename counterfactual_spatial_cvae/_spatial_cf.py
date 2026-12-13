"""
Spatial prototype counterfactual loss.

Fixed joint PCA + KMeans prototypes on real log-normalized expression; per-slice KNN
neighborhood composition descriptors; SLAT-aligned or spatial nearest-neighbor matching
with confidence weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _log_cpm_numpy(counts: np.ndarray, lib: np.ndarray, target_sum: float) -> np.ndarray:
    lib = lib.reshape(-1, 1).astype(np.float64)
    return np.log1p(counts.astype(np.float64) / (lib + 1e-8) * target_sum)


@dataclass
class SpatialCFContext:
    """Precomputed graphs, prototypes, matching, and fixed real descriptors."""

    knn_idx_a: torch.Tensor  # (nA, k)
    knn_w_a: torch.Tensor  # (nA, k)
    knn_idx_b: torch.Tensor  # (nB, k)
    knn_w_b: torch.Tensor  # (nB, k)

    pca_mean: torch.Tensor  # (G,)
    pca_components: torch.Tensor  # (pca_dim, G)
    prototypes: torch.Tensor  # (K, pca_dim)

    match_a_to_b: torch.Tensor  # (nA,) long
    match_b_to_a: torch.Tensor  # (nB,) long
    weight_a: torch.Tensor  # (nA,) float — confidence for A→B
    weight_b: torch.Tensor  # (nB,) float — confidence for B→A

    q_a_real: torch.Tensor  # (nA, K)
    d_a_real: torch.Tensor  # (nA, K)
    q_b_real: torch.Tensor  # (nB, K)
    d_b_real: torch.Tensor  # (nB, K)
    r_mean: torch.Tensor  # (K,) standardization mean for prototype-distance descriptor
    r_std: torch.Tensor  # (K,) standardization std for prototype-distance descriptor
    r_a_real: torch.Tensor  # (nA, K) standardized negative prototype distances
    nr_a_real: torch.Tensor  # (nA, K) KNN mean of r_a_real
    r_b_real: torch.Tensor  # (nB, K) standardized negative prototype distances
    nr_b_real: torch.Tensor  # (nB, K) KNN mean of r_b_real
    prototype_tau: float = 1.0  # effective softmax temperature (adaptive)


def _fit_joint_pca_prototypes(
    x_log: np.ndarray,
    *,
    pca_dim: int,
    n_prototypes: int,
    fit_subsample: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(seed)
    n = x_log.shape[0]
    if n > fit_subsample:
        idx = rng.choice(n, fit_subsample, replace=False)
        x_fit = x_log[idx]
    else:
        x_fit = x_log

    pca_dim = min(pca_dim, x_fit.shape[1] - 1, x_fit.shape[0] - 1)
    pca = PCA(n_components=pca_dim, random_state=seed)
    z_fit = pca.fit_transform(x_fit)
    kmeans = KMeans(n_clusters=n_prototypes, random_state=seed, n_init=10)
    kmeans.fit(z_fit)
    return pca.mean_.astype(np.float32), pca.components_.astype(np.float32), kmeans.cluster_centers_.astype(
        np.float32
    )


def _project_pca(x_log: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (x_log - mean) @ components.T


def _build_knn(coords: np.ndarray, n_neighbors: int) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.neighbors import NearestNeighbors

    k = min(n_neighbors + 1, coords.shape[0])
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(coords)
    dist, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]
    dist = dist[:, 1:]
    w = 1.0 / (dist + 1e-6)
    w = w / w.sum(axis=1, keepdims=True)
    return idx.astype(np.int64), w.astype(np.float32)


def _estimate_prototype_tau(z: np.ndarray, prototypes: np.ndarray, scale: float) -> float:
    """Adaptive temperature so softmax over prototypes stays soft, not one-hot."""
    d2 = ((z[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    min_d2 = d2.min(axis=1)
    return float(max(scale * np.median(min_d2), 1e-6))


def _soft_prototype_assign(
    z: np.ndarray,
    prototypes: np.ndarray,
    tau: float,
) -> np.ndarray:
    # z: (n, d), prototypes: (K, d)
    d2 = ((z[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    logits = -d2 / max(tau, 1e-8)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def _prototype_distance_descriptor(
    z: np.ndarray,
    prototypes: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Standardized negative squared distances to every shared prototype."""
    d2 = ((z[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    return ((-d2 - mean) / std).astype(np.float32)


def _neighborhood_comp(q: np.ndarray, knn_idx: np.ndarray, knn_w: np.ndarray) -> np.ndarray:
    # q: (n, K), knn_idx: (n, k)
    q_neigh = q[knn_idx]  # (n, k, K)
    return (knn_w[..., None] * q_neigh).sum(axis=1).astype(np.float32)


def _spatial_consistency_weights(
    knn_a: np.ndarray,
    knn_b: np.ndarray,
    match_a_to_b: np.ndarray,
) -> np.ndarray:
    """Fraction of A-neighbors whose B-partners fall in B-neighborhood of match[i]."""
    n_a = match_a_to_b.shape[0]
    scores = np.zeros(n_a, dtype=np.float32)
    for i in range(n_a):
        j = int(match_a_to_b[i])
        mapped = match_a_to_b[knn_a[i]]
        b_neigh = set(knn_b[j].tolist())
        if not b_neigh:
            scores[i] = 0.0
            continue
        scores[i] = float(np.mean([m in b_neigh for m in mapped]))
    return scores


def _compute_matching(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    knn_a: np.ndarray,
    knn_b: np.ndarray,
    *,
    aligned_identity: bool,
    obs_a: Optional[object] = None,
    obs_b: Optional[object] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.neighbors import NearestNeighbors

    n_a, n_b = coords_a.shape[0], coords_b.shape[0]

    if aligned_identity and n_a == n_b:
        match_a_to_b = np.arange(n_a, dtype=np.int64)
        match_b_to_a = np.arange(n_b, dtype=np.int64)
    else:
        nn_b = NearestNeighbors(n_neighbors=1).fit(coords_b)
        _, idx_ab = nn_b.kneighbors(coords_a)
        match_a_to_b = idx_ab.ravel().astype(np.int64)

        nn_a = NearestNeighbors(n_neighbors=1).fit(coords_a)
        _, idx_ba = nn_a.kneighbors(coords_b)
        match_b_to_a = idx_ba.ravel().astype(np.int64)

    # Base weight from SLAT distance columns if present on A-side obs.
    weight_a = np.ones(n_a, dtype=np.float32)
    weight_b = np.ones(n_b, dtype=np.float32)
    if obs_a is not None and "slat_match_dist" in obs_a.columns:
        d = np.asarray(obs_a["slat_match_dist"], dtype=np.float32)
        weight_a = np.exp(-d / (np.median(d) + 1e-6)).astype(np.float32)
    if obs_b is not None and "slat_match_dist" in obs_b.columns:
        d = np.asarray(obs_b["slat_match_dist"], dtype=np.float32)
        weight_b = np.exp(-d / (np.median(d) + 1e-6)).astype(np.float32)

    # Spatial consistency modulates confidence.
    cons_a = _spatial_consistency_weights(knn_a, knn_b, match_a_to_b)
    cons_b = _spatial_consistency_weights(knn_b, knn_a, match_b_to_a)
    weight_a = weight_a * (0.5 + 0.5 * cons_a)
    weight_b = weight_b * (0.5 + 0.5 * cons_b)

    # Mutual nearest-neighbor bonus when not strictly SLAT-aligned.
    if not (aligned_identity and n_a == n_b):
        mutual_a = match_b_to_a[match_a_to_b] == np.arange(n_a)
        weight_a = weight_a * np.where(mutual_a, 1.0, 0.5).astype(np.float32)
        mutual_b = match_a_to_b[match_b_to_a] == np.arange(n_b)
        weight_b = weight_b * np.where(mutual_b, 1.0, 0.5).astype(np.float32)

    return match_a_to_b, match_b_to_a, weight_a, weight_b


def build_spatial_cf_context(
    x_log_a: np.ndarray,
    x_log_b: np.ndarray,
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    cfg: ModelConfig,
    *,
    obs_a: Optional[object] = None,
    obs_b: Optional[object] = None,
    aligned_identity: bool = True,
    device: torch.device = torch.device("cpu"),
) -> SpatialCFContext:
    """Build fixed prototype space, KNN graphs, matching, and real descriptors."""
    x_joint = np.vstack([x_log_a, x_log_b]).astype(np.float32)
    pca_mean, pca_comp, prototypes = _fit_joint_pca_prototypes(
        x_joint,
        pca_dim=cfg.prototype_pca_dim,
        n_prototypes=cfg.n_prototypes,
        fit_subsample=cfg.prototype_fit_subsample,
        seed=cfg.prototype_seed,
    )

    knn_a, knn_w_a = _build_knn(coords_a, cfg.cf_n_neighbors)
    knn_b, knn_w_b = _build_knn(coords_b, cfg.cf_n_neighbors)

    match_a_to_b, match_b_to_a, weight_a, weight_b = _compute_matching(
        coords_a,
        coords_b,
        knn_a,
        knn_b,
        aligned_identity=aligned_identity,
        obs_a=obs_a,
        obs_b=obs_b,
    )
    weight_a = np.clip(weight_a, cfg.cf_match_min_weight, None)
    weight_b = np.clip(weight_b, cfg.cf_match_min_weight, None)

    z_a = _project_pca(x_log_a.astype(np.float32), pca_mean, pca_comp)
    z_b = _project_pca(x_log_b.astype(np.float32), pca_mean, pca_comp)
    z_joint = np.vstack([z_a, z_b])
    tau_eff = _estimate_prototype_tau(z_joint, prototypes, cfg.prototype_tau_scale)
    if cfg.prototype_tau > 0:
        tau_eff = max(tau_eff, float(cfg.prototype_tau))

    q_a = _soft_prototype_assign(z_a, prototypes, tau_eff)
    q_b = _soft_prototype_assign(z_b, prototypes, tau_eff)
    d_a = _neighborhood_comp(q_a, knn_a, knn_w_a)
    d_b = _neighborhood_comp(q_b, knn_b, knn_w_b)
    d2_joint = ((z_joint[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=-1)
    r_mean = (-d2_joint).mean(axis=0).astype(np.float32)
    r_std = ((-d2_joint).std(axis=0) + 1e-6).astype(np.float32)
    r_a = _prototype_distance_descriptor(z_a, prototypes, r_mean, r_std)
    r_b = _prototype_distance_descriptor(z_b, prototypes, r_mean, r_std)
    nr_a = _neighborhood_comp(r_a, knn_a, knn_w_a)
    nr_b = _neighborhood_comp(r_b, knn_b, knn_w_b)

    def _t(x, dtype=torch.float32):
        return torch.as_tensor(x, device=device, dtype=dtype)

    return SpatialCFContext(
        knn_idx_a=_t(knn_a, torch.long),
        knn_w_a=_t(knn_w_a),
        knn_idx_b=_t(knn_b, torch.long),
        knn_w_b=_t(knn_w_b),
        pca_mean=_t(pca_mean),
        pca_components=_t(pca_comp),
        prototypes=_t(prototypes),
        match_a_to_b=_t(match_a_to_b, torch.long),
        match_b_to_a=_t(match_b_to_a, torch.long),
        weight_a=_t(weight_a),
        weight_b=_t(weight_b),
        q_a_real=_t(q_a),
        d_a_real=_t(d_a),
        q_b_real=_t(q_b),
        d_b_real=_t(d_b),
        r_mean=_t(r_mean),
        r_std=_t(r_std),
        r_a_real=_t(r_a),
        nr_a_real=_t(nr_a),
        r_b_real=_t(r_b),
        nr_b_real=_t(nr_b),
        prototype_tau=tau_eff,
    )


def _log_cpm_torch(counts: torch.Tensor, lib: torch.Tensor, target_sum: float) -> torch.Tensor:
    if lib.dim() == 1:
        lib = lib.unsqueeze(1)
    return torch.log1p(counts / (lib + 1e-8) * target_sum)


def _soft_assign_torch(
    x_log: torch.Tensor,
    pca_mean: torch.Tensor,
    pca_components: torch.Tensor,
    prototypes: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    z = (x_log - pca_mean) @ pca_components.T
    d2 = torch.cdist(z, prototypes, p=2).pow(2)
    logits = -d2 / max(tau, 1e-8)
    return F.softmax(logits, dim=-1)


def _prototype_distance_descriptor_torch(
    x_log: torch.Tensor,
    pca_mean: torch.Tensor,
    pca_components: torch.Tensor,
    prototypes: torch.Tensor,
    descriptor_mean: torch.Tensor,
    descriptor_std: torch.Tensor,
) -> torch.Tensor:
    """Differentiable descriptor used by the CF loss; does not contain softmax."""
    z = (x_log - pca_mean) @ pca_components.T
    d2 = torch.cdist(z, prototypes, p=2).pow(2)
    return (-d2 - descriptor_mean) / descriptor_std


def _neighborhood_comp_torch(
    q: torch.Tensor,
    center_idx: torch.Tensor,
    knn_idx: torch.Tensor,
    knn_w: torch.Tensor,
) -> torch.Tensor:
    """Composition at ``center_idx`` using prototype assignments ``q`` (all spots)."""
    neigh = knn_idx[center_idx]  # (B, k)
    w = knn_w[center_idx]  # (B, k)
    q_neigh = q[neigh]  # (B, k, K)
    return (w.unsqueeze(-1) * q_neigh).sum(dim=1)


def _weighted_huber(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, delta: float) -> torch.Tensor:
    diff = pred - target
    abs_diff = diff.abs()
    quad = torch.clamp(abs_diff, max=delta)
    lin = abs_diff - quad
    per = 0.5 * quad.pow(2) + delta * lin
    per = per.mean(dim=-1)
    w = weight / (weight.sum() + 1e-8)
    return (w * per).sum()


def prototype_assign_stats(q: torch.Tensor) -> Tuple[float, float]:
    """Mean max prob and mean entropy over spots (diagnostic for softmax saturation)."""
    q_max = q.max(dim=-1).values.mean().item()
    q_entropy = -(q * (q + 1e-8).log()).sum(dim=-1).mean().item()
    return q_max, q_entropy


def spatial_prototype_cf_loss(
    ctx: SpatialCFContext,
    *,
    r_aa_rows: torch.Tensor,
    r_ab_rows: torch.Tensor,
    r_bb_rows: torch.Tensor,
    r_ba_rows: torch.Tensor,
    q_aa_rows: torch.Tensor,
    q_ab_rows: torch.Tensor,
    q_bb_rows: torch.Tensor,
    q_ba_rows: torch.Tensor,
    all_idx_a: torch.Tensor,
    all_idx_b: torch.Tensor,
    idx_a: torch.Tensor,
    idx_b: torch.Tensor,
    n_a: int,
    n_b: int,
    node_weight: float,
    local_weight: float,
    absolute_weight: float,
    huber_delta: float,
    log_stats: bool = False,
) -> torch.Tensor:
    """
    Prototype-distance descriptor **delta** matching, plus optional absolute term.

    ``r`` is the standardized negative squared distance to each shared prototype.
    Unlike ``q=softmax(r/tau)``, it cannot lose gradients through a saturated
    softmax. ``q`` is retained only for saturation diagnostics.
    """
    device = r_ab_rows.device
    lookup_a = torch.full((n_a,), -1, dtype=torch.long, device=device)
    lookup_b = torch.full((n_b,), -1, dtype=torch.long, device=device)
    lookup_a[all_idx_a] = torch.arange(all_idx_a.shape[0], device=device, dtype=torch.long)
    lookup_b[all_idx_b] = torch.arange(all_idx_b.shape[0], device=device, dtype=torch.long)

    center_rows_a = lookup_a[idx_a]
    center_rows_b = lookup_b[idx_b]

    r_aa_center = r_aa_rows[center_rows_a]
    r_ab_center = r_ab_rows[center_rows_a]
    r_bb_center = r_bb_rows[center_rows_b]
    r_ba_center = r_ba_rows[center_rows_b]

    neigh_a = ctx.knn_idx_a[idx_a]
    neigh_b = ctx.knn_idx_b[idx_b]
    w_a = ctx.knn_w_a[idx_a].unsqueeze(-1)
    w_b = ctx.knn_w_b[idx_b].unsqueeze(-1)

    nr_aa_pred = (w_a * r_aa_rows[lookup_a[neigh_a]]).sum(dim=1)
    nr_ab_pred = (w_a * r_ab_rows[lookup_a[neigh_a]]).sum(dim=1)
    nr_bb_pred = (w_b * r_bb_rows[lookup_b[neigh_b]]).sum(dim=1)
    nr_ba_pred = (w_b * r_ba_rows[lookup_b[neigh_b]]).sum(dim=1)

    matched_b = ctx.match_a_to_b[idx_a]
    matched_a = ctx.match_b_to_a[idx_b]
    w_ab = ctx.weight_a[idx_a]
    w_ba = ctx.weight_b[idx_b]

    delta_r_tgt_ab = ctx.r_b_real[matched_b] - ctx.r_a_real[idx_a]
    delta_r_tgt_ba = ctx.r_a_real[matched_a] - ctx.r_b_real[idx_b]
    delta_nr_tgt_ab = ctx.nr_b_real[matched_b] - ctx.nr_a_real[idx_a]
    delta_nr_tgt_ba = ctx.nr_a_real[matched_a] - ctx.nr_b_real[idx_b]

    delta_r_pred_ab = r_ab_center - r_aa_center
    delta_r_pred_ba = r_ba_center - r_bb_center
    delta_nr_pred_ab = nr_ab_pred - nr_aa_pred
    delta_nr_pred_ba = nr_ba_pred - nr_bb_pred

    loss_delta_node = _weighted_huber(delta_r_pred_ab, delta_r_tgt_ab, w_ab, huber_delta) + _weighted_huber(
        delta_r_pred_ba, delta_r_tgt_ba, w_ba, huber_delta
    )
    loss_delta_local = _weighted_huber(delta_nr_pred_ab, delta_nr_tgt_ab, w_ab, huber_delta) + _weighted_huber(
        delta_nr_pred_ba, delta_nr_tgt_ba, w_ba, huber_delta
    )

    loss_abs_node = _weighted_huber(r_ab_center, ctx.r_b_real[matched_b], w_ab, huber_delta) + _weighted_huber(
        r_ba_center, ctx.r_a_real[matched_a], w_ba, huber_delta
    )
    loss_abs_local = _weighted_huber(nr_ab_pred, ctx.nr_b_real[matched_b], w_ab, huber_delta) + _weighted_huber(
        nr_ba_pred, ctx.nr_a_real[matched_a], w_ba, huber_delta
    )

    if log_stats:
        q_max_ab, q_ent_ab = prototype_assign_stats(q_ab_rows)
        q_max_aa, q_ent_aa = prototype_assign_stats(q_aa_rows)
        print(
            f"[SpatialCF] tau={ctx.prototype_tau:.4f}"
            f"  q_max(cf/self)={q_max_ab:.4f}/{q_max_aa:.4f}"
            f"  q_entropy(cf/self)={q_ent_ab:.4f}/{q_ent_aa:.4f}"
            f"  |Δr_pred|={delta_r_pred_ab.abs().mean().item():.4f}"
            f"  |Δr_tgt|={delta_r_tgt_ab.abs().mean().item():.4f}"
        )

    loss_delta = node_weight * loss_delta_node + local_weight * loss_delta_local
    loss_abs = node_weight * loss_abs_node + local_weight * loss_abs_local
    return loss_delta + absolute_weight * loss_abs


def expand_indices_with_neighbors(
    center_idx: torch.Tensor,
    knn_idx: torch.Tensor,
) -> torch.Tensor:
    """Union of center spots and their KNN neighbors (global indices)."""
    neigh = knn_idx[center_idx]
    return torch.unique(torch.cat([center_idx, neigh.reshape(-1)]))

