"""
AnnData preprocessing for paired spatial × condition counterfactual CVAE.

- ``prepare_paired_anndata``: no SLAT — for simulated / already spot-matched pairs (e.g. DLPFC sim).
- ``prepare_paired_anndata_without_slat``: subsample + gene filter, **no** SLAT matching (ablation).
- ``prepare_paired_anndata_with_slat``: SLAT alignment + gene filter — for real paired slices (Fig.~4–6).

Raw counts must live in ``adata.X`` or ``adata.layers["count"]`` / ``layers["counts"]`` before calling.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple, Union

import anndata as ad
import numpy as np

try:
    import scanpy as sc
except ImportError as e:
    sc = None  # type: ignore
    _SCANPY_ERR = e
else:
    _SCANPY_ERR = None


def _require_scanpy() -> None:
    if sc is None:
        raise ImportError(
            "scanpy is required for normalize_total/log1p preprocessing. "
            "Install with `pip install scanpy`."
        ) from _SCANPY_ERR


def ensure_count_layer(adata: ad.AnnData, count_layer: str = "count") -> ad.AnnData:
    """Ensure ``layers[count_layer]`` holds raw counts (copy from ``X`` or common aliases)."""
    if count_layer in adata.layers:
        return adata
    if "counts" in adata.layers:
        adata.layers[count_layer] = adata.layers["counts"].copy()
        return adata
    adata.layers[count_layer] = adata.X.copy()
    return adata


def normalize_log_layer(
    adata: ad.AnnData,
    *,
    count_layer: str = "count",
    log_norm_layer: str = "log_norm",
    target_sum: float = 1e4,
) -> ad.AnnData:
    """
    Sets ``obs['library_size']``, then Scanpy normalize_total + log1p, stores result in ``layers[log_norm_layer]``.
    Leaves ``layers[count_layer]`` as raw counts; ``adata.X`` becomes log-normalized matrix (Scanpy convention).
    """
    _require_scanpy()
    ensure_count_layer(adata, count_layer)
    adata.obs["library_size"] = np.asarray(adata.layers[count_layer].sum(axis=1)).ravel()
    adata.X = adata.layers[count_layer].copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    adata.layers[log_norm_layer] = adata.X.copy()
    return adata


def _rms_radius(c: np.ndarray) -> float:
    return float(np.sqrt((c ** 2).sum(axis=1).mean())) or 1.0


def joint_normalize_spatial(
    adata_A: ad.AnnData,
    adata_B: ad.AnnData,
    *,
    spatial_key: str = "spatial",
    per_slice_scale: bool = False,
) -> Tuple[ad.AnnData, ad.AnnData]:
    """
    Jointly scale both slides' coordinates to approximately [-1, 1] (same as DLPFC / tutorial scripts).

    ``per_slice_scale=True`` first rescales each centred slide to unit RMS radius, so slides of
    different physical size (e.g. different developmental stages) share one anatomical frame.
    """
    ca = np.asarray(adata_A.obsm[spatial_key], dtype=np.float32)
    cb = np.asarray(adata_B.obsm[spatial_key], dtype=np.float32)
    ca_c = ca - ca.mean(axis=0)
    cb_c = cb - cb.mean(axis=0)
    if per_slice_scale:
        ca_c = ca_c / _rms_radius(ca_c)
        cb_c = cb_c / _rms_radius(cb_c)
    all_c = np.concatenate([ca_c, cb_c], axis=0)
    global_min = all_c.min(axis=0)
    global_max = all_c.max(axis=0)
    scale = np.maximum(global_max - global_min, 1e-6)
    adata_A.obsm[spatial_key] = 2.0 * (ca_c - global_min) / scale - 1.0
    adata_B.obsm[spatial_key] = 2.0 * (cb_c - global_min) / scale - 1.0
    return adata_A, adata_B


def prepare_paired_anndata(
    adata_A: ad.AnnData,
    adata_B: ad.AnnData,
    *,
    copy: bool = True,
    count_layer: str = "count",
    log_norm_layer: str = "log_norm",
    target_sum: float = 1e4,
    joint_normalize_spatial_coords: bool = True,
    spatial_key: str = "spatial",
) -> Tuple[ad.AnnData, ad.AnnData]:
    """
    Full preprocessing for a matched pair (condition A / condition B) **without** SLAT.

    Use this for simulated data or when spots are already in 1:1 correspondence.
    """
    a = adata_A.copy() if copy else adata_A
    b = adata_B.copy() if copy else adata_B
    normalize_log_layer(a, count_layer=count_layer, log_norm_layer=log_norm_layer, target_sum=target_sum)
    normalize_log_layer(b, count_layer=count_layer, log_norm_layer=log_norm_layer, target_sum=target_sum)
    if joint_normalize_spatial_coords:
        joint_normalize_spatial(a, b, spatial_key=spatial_key)
    return a, b


def filter_genes_paired_mosta_style(
    adata_list: List[ad.AnnData],
    *,
    min_counts: int = 100,
    min_cells: int = 50,
) -> Tuple[ad.AnnData, ad.AnnData]:
    """
    Intersect genes and filter by pooled expression (matches ``spatialmeta_tutorial/Fig3.ipynb`` ``_filter_genes``).
    """
    if len(adata_list) != 2:
        raise ValueError("Expected exactly two AnnData objects.")
    common_genes = adata_list[0].var_names.intersection(adata_list[1].var_names)
    ad0 = adata_list[0][:, common_genes].copy()
    ad1 = adata_list[1][:, common_genes].copy()

    total_X = ad0.X + ad1.X
    gene_counts = np.asarray(total_X.sum(axis=0)).ravel()
    gene_cells = np.asarray((total_X > 0).sum(axis=0)).ravel()

    mask_expr = (gene_counts >= min_counts) & (gene_cells >= min_cells)
    mt_pattern = re.compile(r"^mt[-_]", re.IGNORECASE)
    mask_not_mt = ~ad0.var_names.str.match(mt_pattern)
    rp_pattern = re.compile(r"^RP[LS]", re.IGNORECASE)
    mask_not_rp = ~ad0.var_names.str.match(rp_pattern)

    final_mask = mask_expr & mask_not_mt & mask_not_rp
    return ad0[:, final_mask].copy(), ad1[:, final_mask].copy()


def _require_slat() -> None:
    try:
        import scSLAT  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "SLAT preprocessing requires the scSLAT package. "
            "Install it in the same environment used for the SpatialMETA tutorials, "
            "then retry (see https://github.com/zhanglabtools/scSLAT)."
        ) from e


def _normalize_log_for_slat_pca(adata: ad.AnnData, *, target_sum: float = 1e4) -> ad.AnnData:
    """In-place: set X from raw counts, normalize_total + log1p (for PCA / SLAT graph)."""
    _require_scanpy()
    ensure_count_layer(adata)
    adata.X = adata.layers["count"].copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    return adata


def _ensure_pca_obsm(adata: ad.AnnData, n_comps: int = 50) -> None:
    _require_scanpy()
    if "X_pca" in adata.obsm:
        return
    n = min(int(n_comps), max(2, adata.n_vars - 1))
    sc.tl.pca(adata, n_comps=n)


def _finalize_paired_training_anndata(
    ad_ref_raw: ad.AnnData,
    ad_qry_raw: ad.AnnData,
    ad0_f: ad.AnnData,
    ad1_f: ad.AnnData,
    *,
    count_layer: str,
    log_norm_layer: str,
    target_sum: float,
    store_spatial_raw: bool,
    spatial_key: str,
    joint_normalize_spatial_coords: bool,
    per_slice_spatial_scale: bool = False,
) -> Tuple[ad.AnnData, ad.AnnData]:
    """Restore raw counts on filtered spots/genes, then log-norm (+ optional joint spatial)."""
    import scipy.sparse as sp

    ad0_raw = ad_ref_raw[ad0_f.obs_names, ad0_f.var_names].copy()
    ad1_raw = ad_qry_raw[ad1_f.obs_names, ad1_f.var_names].copy()
    ad0_raw.obsm = ad0_f.obsm.copy()
    ad1_raw.obsm = ad1_f.obsm.copy()

    for adata in (ad0_raw, ad1_raw):
        if not sp.issparse(adata.X):
            adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
        else:
            adata.X = adata.X.astype(np.float32)
        adata.layers[count_layer] = adata.X.copy()
        if store_spatial_raw and spatial_key in adata.obsm:
            adata.obsm["spatial_raw"] = np.asarray(adata.obsm[spatial_key], dtype=np.float32).copy()

    normalize_log_layer(ad0_raw, count_layer=count_layer, log_norm_layer=log_norm_layer, target_sum=target_sum)
    normalize_log_layer(ad1_raw, count_layer=count_layer, log_norm_layer=log_norm_layer, target_sum=target_sum)

    if joint_normalize_spatial_coords:
        joint_normalize_spatial(ad0_raw, ad1_raw, spatial_key=spatial_key, per_slice_scale=per_slice_spatial_scale)

    return ad0_raw, ad1_raw


def _subsample_pair_raw(
    adata_ref_raw: ad.AnnData,
    adata_qry_raw: ad.AnnData,
    *,
    copy: bool,
    count_layer: str,
    subsample_n_obs: Optional[int],
    subsample_random_state: int,
) -> Tuple[ad.AnnData, ad.AnnData]:
    _require_scanpy()
    ad_ref_raw = adata_ref_raw.copy() if copy else adata_ref_raw
    ad_qry_raw = adata_qry_raw.copy() if copy else adata_qry_raw

    ensure_count_layer(ad_ref_raw, count_layer)
    ensure_count_layer(ad_qry_raw, count_layer)
    ad_ref_raw.X = ad_ref_raw.layers[count_layer].copy()
    ad_qry_raw.X = ad_qry_raw.layers[count_layer].copy()

    if subsample_n_obs is not None:
        sc.pp.subsample(ad_ref_raw, n_obs=subsample_n_obs, random_state=subsample_random_state)
        sc.pp.subsample(ad_qry_raw, n_obs=subsample_n_obs, random_state=subsample_random_state)

    return ad_ref_raw, ad_qry_raw


def _apply_gene_filter_pair(
    ad0: ad.AnnData,
    ad1: ad.AnnData,
    *,
    filter_genes: bool,
    filter_min_counts: int,
    filter_min_cells: int,
    gene_filter_fn: Optional[Callable[[List[ad.AnnData]], Tuple[ad.AnnData, ad.AnnData]]],
) -> Tuple[ad.AnnData, ad.AnnData]:
    if gene_filter_fn is not None:
        return gene_filter_fn([ad0, ad1])
    if filter_genes:
        return filter_genes_paired_mosta_style(
            [ad0, ad1],
            min_counts=filter_min_counts,
            min_cells=filter_min_cells,
        )
    return ad0.copy(), ad1.copy()


def prepare_paired_anndata_without_slat(
    adata_ref_raw: ad.AnnData,
    adata_qry_raw: ad.AnnData,
    *,
    copy: bool = True,
    subsample_n_obs: Optional[int] = None,
    subsample_random_state: int = 0,
    filter_genes: bool = True,
    filter_min_counts: int = 100,
    filter_min_cells: int = 50,
    gene_filter_fn: Optional[Callable[[List[ad.AnnData]], Tuple[ad.AnnData, ad.AnnData]]] = None,
    count_layer: str = "count",
    log_norm_layer: str = "log_norm",
    target_sum: float = 1e4,
    store_spatial_raw: bool = True,
    spatial_key: str = "spatial",
    joint_normalize_spatial_coords: bool = True,
) -> Tuple[ad.AnnData, ad.AnnData, ad.AnnData, ad.AnnData]:
    """
    Same preprocess as ``prepare_paired_anndata_with_slat`` but **skip SLAT matching**.

    Spots in A/B are independently subsampled (no cross-section correspondence).
    Returns ``(ad_ref, ad_qry, ad0_raw, ad1_raw)`` with the same roles as the SLAT path,
    so notebooks can toggle alignment without changing downstream code.
    """
    _require_scanpy()

    ad_ref_raw, ad_qry_raw = _subsample_pair_raw(
        adata_ref_raw,
        adata_qry_raw,
        copy=copy,
        count_layer=count_layer,
        subsample_n_obs=subsample_n_obs,
        subsample_random_state=subsample_random_state,
    )

    ad_ref = ad_ref_raw.copy()
    ad_qry = ad_qry_raw.copy()
    ensure_count_layer(ad_ref, count_layer)
    ensure_count_layer(ad_qry, count_layer)
    _normalize_log_for_slat_pca(ad_ref, target_sum=target_sum)
    _normalize_log_for_slat_pca(ad_qry, target_sum=target_sum)

    # No SLAT: use independently subsampled spots as-is (not reordered / matched).
    ad0_f, ad1_f = _apply_gene_filter_pair(
        ad_ref,
        ad_qry,
        filter_genes=filter_genes,
        filter_min_counts=filter_min_counts,
        filter_min_cells=filter_min_cells,
        gene_filter_fn=gene_filter_fn,
    )

    ad0_raw, ad1_raw = _finalize_paired_training_anndata(
        ad_ref_raw,
        ad_qry_raw,
        ad0_f,
        ad1_f,
        count_layer=count_layer,
        log_norm_layer=log_norm_layer,
        target_sum=target_sum,
        store_spatial_raw=store_spatial_raw,
        spatial_key=spatial_key,
        joint_normalize_spatial_coords=joint_normalize_spatial_coords,
    )
    return ad_ref, ad_qry, ad0_raw, ad1_raw


def prepare_paired_anndata_with_slat(
    adata_ref_raw: ad.AnnData,
    adata_qry_raw: ad.AnnData,
    *,
    copy: bool = True,
    n_pca: int = 50,
    slat_feature: str = "pca",
    slat_device: Optional[Union[str, object]] = None,
    subsample_n_obs: Optional[int] = None,
    subsample_random_state: int = 0,
    filter_genes: bool = True,
    filter_min_counts: int = 100,
    filter_min_cells: int = 50,
    gene_filter_fn: Optional[Callable[[List[ad.AnnData]], Tuple[ad.AnnData, ad.AnnData]]] = None,
    count_layer: str = "count",
    log_norm_layer: str = "log_norm",
    target_sum: float = 1e4,
    store_spatial_raw: bool = True,
    spatial_key: str = "spatial",
    joint_normalize_spatial_coords: bool = True,
) -> Tuple[ad.AnnData, ad.AnnData, ad.AnnData, ad.AnnData]:

    _require_scanpy()
    _require_slat()

    from .preprocess_slat import do_slat_pair, get_the_feature_new

    ad_ref_raw, ad_qry_raw = _subsample_pair_raw(
        adata_ref_raw,
        adata_qry_raw,
        copy=copy,
        count_layer=count_layer,
        subsample_n_obs=subsample_n_obs,
        subsample_random_state=subsample_random_state,
    )

    ad_ref = ad_ref_raw.copy()
    ad_qry = ad_qry_raw.copy()
    ensure_count_layer(ad_ref, count_layer)
    ensure_count_layer(ad_qry, count_layer)

    _normalize_log_for_slat_pca(ad_ref, target_sum=target_sum)
    _normalize_log_for_slat_pca(ad_qry, target_sum=target_sum)

    _ensure_pca_obsm(ad_ref, n_comps=n_pca)
    _ensure_pca_obsm(ad_qry, n_comps=n_pca)

    _, best = do_slat_pair(ad_ref, ad_qry, feature=slat_feature, device=slat_device)
    matching = best[0]
    _, _, _, _, ad0_aligned, ad1_aligned = get_the_feature_new([ad_ref, ad_qry], [matching])

    ad0_f, ad1_f = _apply_gene_filter_pair(
        ad0_aligned,
        ad1_aligned,
        filter_genes=filter_genes,
        filter_min_counts=filter_min_counts,
        filter_min_cells=filter_min_cells,
        gene_filter_fn=gene_filter_fn,
    )

    ad0_raw, ad1_raw = _finalize_paired_training_anndata(
        ad_ref_raw,
        ad_qry_raw,
        ad0_f,
        ad1_f,
        count_layer=count_layer,
        log_norm_layer=log_norm_layer,
        target_sum=target_sum,
        store_spatial_raw=store_spatial_raw,
        spatial_key=spatial_key,
        joint_normalize_spatial_coords=joint_normalize_spatial_coords,
    )
    return ad_ref, ad_qry, ad0_raw, ad1_raw


def _per_slice_centered_embedding(
    x_a: np.ndarray, x_b: np.ndarray, *, n_pcs: int, n_genes: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Joint PCA after removing each slide's mean, so the global condition shift is not matched on."""
    x_a = x_a - x_a.mean(axis=0)
    x_b = x_b - x_b.mean(axis=0)
    x = np.vstack([x_a, x_b])
    keep = np.argsort(x.var(axis=0))[::-1][: min(n_genes, x.shape[1])]
    x = x[:, keep]
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    z = u[:, :n_pcs] * s[:n_pcs]
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    return z[: len(x_a)], z[len(x_a):]


def hybrid_nn_pairing(
    x_log_a: np.ndarray,
    x_log_b: np.ndarray,
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    *,
    expr_weight: float = 2.0,
    n_pcs: int = 30,
    n_genes: int = 2000,
    chunk: int = 2048,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Bidirectional nearest neighbours under ``d_spatial^2 / med + expr_weight * d_expr^2 / med``.

    Coordinates are centred and scaled to unit RMS radius per slide; expression distance is
    ``2 - 2 cos`` between per-slide-centred joint PCA embeddings. Returns
    ``(match_a_to_b, cost_a_to_b, match_b_to_a, cost_b_to_a)``.
    """
    ca = np.asarray(coords_a, dtype=np.float64)[:, :2]
    cb = np.asarray(coords_b, dtype=np.float64)[:, :2]
    ca = ca - ca.mean(axis=0)
    cb = cb - cb.mean(axis=0)
    ca /= _rms_radius(ca)
    cb /= _rms_radius(cb)
    za, zb = _per_slice_centered_embedding(x_log_a, x_log_b, n_pcs=n_pcs, n_genes=n_genes)

    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(ca), 20000)
    ib = rng.integers(0, len(cb), 20000)
    med_s = np.median(((ca[ia] - cb[ib]) ** 2).sum(axis=1))
    med_e = np.median(2.0 - 2.0 * (za[ia] * zb[ib]).sum(axis=1))

    def _cost(rows_c, rows_z, cols_c, cols_z):
        d_s = (rows_c ** 2).sum(1)[:, None] + (cols_c ** 2).sum(1)[None, :] - 2.0 * rows_c @ cols_c.T
        d_e = 2.0 - 2.0 * rows_z @ cols_z.T
        return np.maximum(d_s, 0.0) / med_s + expr_weight * d_e / med_e

    def _nn(src_c, src_z, dst_c, dst_z):
        idx = np.empty(len(src_c), dtype=np.int64)
        cost = np.empty(len(src_c), dtype=np.float64)
        for s in range(0, len(src_c), chunk):
            c = _cost(src_c[s:s + chunk], src_z[s:s + chunk], dst_c, dst_z)
            j = c.argmin(axis=1)
            idx[s:s + chunk] = j
            cost[s:s + chunk] = c[np.arange(len(j)), j]
        return idx, cost

    m_ab, c_ab = _nn(ca, za, cb, zb)
    m_ba, c_ba = _nn(cb, zb, ca, za)
    return m_ab, c_ab, m_ba, c_ba


def prepare_paired_anndata_hybrid(
    adata_ref_raw: ad.AnnData,
    adata_qry_raw: ad.AnnData,
    *,
    copy: bool = True,
    subsample_n_obs: Optional[int] = None,
    subsample_random_state: int = 0,
    expr_weight: float = 2.0,
    n_pcs: int = 30,
    n_genes: int = 2000,
    filter_genes: bool = True,
    filter_min_counts: int = 100,
    filter_min_cells: int = 50,
    gene_filter_fn: Optional[Callable[[List[ad.AnnData]], Tuple[ad.AnnData, ad.AnnData]]] = None,
    count_layer: str = "count",
    log_norm_layer: str = "log_norm",
    target_sum: float = 1e4,
    store_spatial_raw: bool = True,
    spatial_key: str = "spatial",
    joint_normalize_spatial_coords: bool = True,
    per_slice_spatial_scale: bool = True,
) -> Tuple[ad.AnnData, ad.AnnData, ad.AnnData, ad.AnnData]:
    """
    Keep every spot of both slides and pair them by bidirectional spatial+expression nearest neighbours.

    Unlike the SLAT path, ``ad1_raw`` is not reordered or duplicated: A and B keep all their own
    spots for reconstruction. Pairs are stored in ``obs['pair_idx']`` (row index into the other
    slide) and ``obs['pair_cost']``; the model picks them up automatically (``pairing_from_obs``).
    """
    _require_scanpy()

    ad_ref_raw, ad_qry_raw = _subsample_pair_raw(
        adata_ref_raw,
        adata_qry_raw,
        copy=copy,
        count_layer=count_layer,
        subsample_n_obs=subsample_n_obs,
        subsample_random_state=subsample_random_state,
    )

    ad_ref = ad_ref_raw.copy()
    ad_qry = ad_qry_raw.copy()
    ensure_count_layer(ad_ref, count_layer)
    ensure_count_layer(ad_qry, count_layer)
    _normalize_log_for_slat_pca(ad_ref, target_sum=target_sum)
    _normalize_log_for_slat_pca(ad_qry, target_sum=target_sum)

    ad0_f, ad1_f = _apply_gene_filter_pair(
        ad_ref,
        ad_qry,
        filter_genes=filter_genes,
        filter_min_counts=filter_min_counts,
        filter_min_cells=filter_min_cells,
        gene_filter_fn=gene_filter_fn,
    )

    ad0_raw, ad1_raw = _finalize_paired_training_anndata(
        ad_ref_raw,
        ad_qry_raw,
        ad0_f,
        ad1_f,
        count_layer=count_layer,
        log_norm_layer=log_norm_layer,
        target_sum=target_sum,
        store_spatial_raw=store_spatial_raw,
        spatial_key=spatial_key,
        joint_normalize_spatial_coords=joint_normalize_spatial_coords,
        per_slice_spatial_scale=per_slice_spatial_scale,
    )

    def _dense(x):
        return x.toarray() if hasattr(x, "toarray") else np.asarray(x)

    m_ab, c_ab, m_ba, c_ba = hybrid_nn_pairing(
        _dense(ad0_raw.layers[log_norm_layer]),
        _dense(ad1_raw.layers[log_norm_layer]),
        ad0_raw.obsm["spatial_raw"] if "spatial_raw" in ad0_raw.obsm else ad0_raw.obsm[spatial_key],
        ad1_raw.obsm["spatial_raw"] if "spatial_raw" in ad1_raw.obsm else ad1_raw.obsm[spatial_key],
        expr_weight=expr_weight,
        n_pcs=n_pcs,
        n_genes=n_genes,
    )
    ad0_raw.obs["pair_idx"] = m_ab
    ad0_raw.obs["pair_cost"] = c_ab
    ad1_raw.obs["pair_idx"] = m_ba
    ad1_raw.obs["pair_cost"] = c_ba
    return ad_ref, ad_qry, ad0_raw, ad1_raw
