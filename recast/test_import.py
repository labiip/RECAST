"""Assert-based smoke check for the packaged spenc_kl1e4 stack."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from counterfactual_spatial_cvae import CounterfactualSpatialCVAE, preset_fig3_recommended, recommend_batch_size
from recast import build_spenc_kl1e4, cross_scores
from recast.build import SOFT_KW, WARMUP_KL_BETA
from recast.spatial_encoder import SPENC_K


def main():
    assert WARMUP_KL_BETA == 1e-4
    assert SPENC_K == 6
    assert SOFT_KW == dict(k=19, sigma=2.0, mode="E")
    assert recommend_batch_size(10000, 10000, cap=64) <= 64
    preset = preset_fig3_recommended()
    assert preset.model.n_latent == 128
    assert callable(build_spenc_kl1e4)
    assert callable(cross_scores)
    assert CounterfactualSpatialCVAE is not None
    print("ok")


if __name__ == "__main__":
    main()
