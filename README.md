# spenc_kl1e4 XORTH (MOSTA E14.5 ↔ E16.5)

Minimal code used by the experiment

`crossfit_A2_B1_spenc_kl1e4_top5000`

(two-fold counterfactual spatial CVAE + soft pairing + spatial-context encoder + XORTH scoring).

## Layout

```
counterfactual_spatial_cvae/   # core model (CVAE + spatial CF loss + hybrid pairing preprocess)
recast/                        # spenc_kl1e4 wrappers only
  build.py                     # build_spenc_kl1e4()
  soft_pair.py                 # SoftE19 cross term
  spatial_encoder.py           # 6-NN spatial-context encoder
  spectral.py                  # Laplacian basis + Poisson GLM
  xorth_score.py               # XORTH / ORTH from fold coefs
scripts/run_mosta_crossfit.py  # end-to-end MOSTA crossfit runner
```

## Recipe (`spenc_kl1e4`)

| Piece | Setting |
|-------|---------|
| Preset | `preset_fig3_recommended` + `spatial_prototype` CF |
| Pairing | hybrid NN in `obs['pair_idx']`, SoftE19 (k=19, σ=2) |
| Encoder | shared expression encoder + 6-NN spatial context |
| Coord canvas | zeroed (`nocoord`) |
| Train | warmup 200 (KL β=1e-4) + oracle 80 |
| Genes | top-5000 pooled raw counts across A1/A2/B1/B2 |
| Split | binomial half-counts, seed 419; fold seeds 42/43 |
| Score | XORTH at K ∈ {20, 50, 80} |

## Install

```bash
conda create -n spenc python=3.10 -y && conda activate spenc
# install torch matching your CUDA, then:
pip install -e .
```

Needs: `torch`, `numpy`, `scipy`, `scikit-learn`, `tqdm`, `anndata`, `scanpy`, `pandas`.

## Run (A2_B1)

Point `--data-root` at a folder with MOSTA h5ads:

- `E14.5_E1S1.MOSTA.h5ad` (or `E14.5_E1S1.MOSTA .h5ad`)
- `E14.5_E1S2.MOSTA.h5ad`
- `E16.5_E1S1.MOSTA.h5ad`
- `E16.5_E1S2.MOSTA.h5ad`

```bash
python scripts/run_mosta_crossfit.py run \
  --pair A2_B1 --device cuda:0 \
  --data-root /path/to/MOSTA/original \
  --out-root ./experiments
```

Outputs land in `experiments/mosta_e145_e165/crossfit_A2_B1_spenc_kl1e4_top5000/`
(`pair.pkl`, `*.pt`, `xorth.csv`, `report.txt`, …).

## Provenance

Extracted from SpatialMETA `counterfactual_spatial_cvae` + the
`mosta_e145_e165_xorth.py` / `ablation.py` / `overnight.py` experiment glue.
See `SOURCE.md` for file mapping. Ablation suite / SLAT / drift-score code omitted on purpose.
