"""Build the spenc_kl1e4 model used by MOSTA A2_B1 crossfit XORTH."""

from __future__ import annotations

import random

import numpy as np
import torch

from counterfactual_spatial_cvae import CounterfactualSpatialCVAE, preset_fig3_recommended

from .soft_pair import attach_soft, gpu_rows
from .spatial_encoder import SPENC_K, attach_spatial_encoder

# Recipe locked for crossfit_A2_B1_spenc_kl1e4_top5000
WARMUP_KL_BETA = 1e-4
SOFT_KW = dict(k=19, sigma=2.0, mode="E")  # softE19


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_spenc_kl1e4(ad0, ad1, device, seed, *, spenc_k=SPENC_K, kl_beta=WARMUP_KL_BETA):
    """nocoord + softE19 + spatial encoder (k=6) + warmup KL beta hook."""
    set_seed(seed)
    preset = preset_fig3_recommended()
    preset.model.cf_loss_type = "spatial_prototype"
    preset.model.prototype_tau_scale = 5
    preset.model.pairing_from_obs = True
    model = CounterfactualSpatialCVAE.from_adata(ad0, ad1, model_config=preset.model, device=device)

    gpu_rows(model)
    attach_soft(model, ad0, ad1, **SOFT_KW)
    attach_spatial_encoder(model, ad0, ad1, k=spenc_k)

    # Warmup-only KL: total = recon_A + recon_B + beta * KL (oracle freezes encoder).
    beta = float(kl_beta)
    orig_fwd = model.forward
    model._kl_beta = beta
    model._loss_parts = {}

    def fwd_kl(*a, **k):
        out = orig_fwd(*a, **k)
        L = out[2]
        with torch.no_grad():
            model._loss_parts = {
                "recon_A_pure": float(L["recon_A"].detach().mean()),
                "recon_B": float(L["recon_B"].detach().mean()),
                "kld": float(L["kld"].detach().mean()),
                "beta_kld": float((beta * L["kld"]).detach().mean()),
            }
        L["recon_A"] = L["recon_A"] + beta * L["kld"]
        return out

    model.forward = fwd_kl
    # Zero coordinate canvas (nocoord).
    model.pos_backbone.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
    return model, preset
