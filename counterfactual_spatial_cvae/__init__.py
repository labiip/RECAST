"""Counterfactual spatial CVAE (core model for spenc_kl1e4 / XORTH)."""

from .config import (
    ExperimentPreset,
    ModelConfig,
    TrainingConfig,
    TrainingSchedule,
    preset_dlpfc_sim_baseline,
    preset_fig3_recommended,
    preset_fig6,
    recommend_batch_size,
)
from .model import CounterfactualSpatialCVAE
from .preprocess import (
    ensure_count_layer,
    filter_genes_paired_mosta_style,
    joint_normalize_spatial,
    normalize_log_layer,
    prepare_paired_anndata,
    prepare_paired_anndata_hybrid,
    prepare_paired_anndata_without_slat,
)

__all__ = [
    "CounterfactualSpatialCVAE",
    "ModelConfig",
    "TrainingConfig",
    "TrainingSchedule",
    "ExperimentPreset",
    "preset_fig3_recommended",
    "preset_fig6",
    "preset_dlpfc_sim_baseline",
    "recommend_batch_size",
    "prepare_paired_anndata",
    "prepare_paired_anndata_hybrid",
    "prepare_paired_anndata_without_slat",
    "filter_genes_paired_mosta_style",
    "normalize_log_layer",
    "ensure_count_layer",
    "joint_normalize_spatial",
]

__version__ = "0.1.0"
