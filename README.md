RECAST
Code for the spenc_kl1e4 recipe: a counterfactual spatial CVAE with soft pairing and a spatial-context encoder, followed by XORTH scoring.

Repository structure

.
├── counterfactual_spatial_cvae/   # core counterfactual spatial CVAE
│   ├── __init__.py
│   ├── config.py                  # model and training presets
│   ├── model.py                   # CounterfactualSpatialCVAE
│   ├── preprocess.py              # paired AnnData preprocessing
│   ├── _spatial_cf.py             # spatial prototype counterfactual loss
│   ├── _loss.py                   # reconstruction loss
│   └── _distributions.py          # zero-inflated negative binomial
├── recast/                        # wrappers for the spenc_kl1e4 recipe
│   ├── __init__.py
│   ├── build.py                   # build_spenc_kl1e4()
│   ├── soft_pair.py               # SoftE19 pairing
│   ├── spatial_encoder.py         # 6-NN spatial-context encoder
│   ├── spectral.py                # Laplacian basis and Poisson GLM
│   ├── xorth_score.py             # XORTH / ORTH scores
│   └── test_import.py             # import smoke check
├── scripts/
│   └── run_mosta_crossfit.py      # end-to-end runner for the representative example
├── pyproject.toml
├── SOURCE.md                      # mapping back to the original SpatialMETA files
├── README.md
└── .gitignore
Installation

conda create -n recast python=3.10 -y
conda activate recast
# Install a PyTorch build that matches your CUDA version, then:
pip install -e .
Dependencies are listed in pyproject.toml: torch, numpy, scipy, scikit-learn, tqdm, anndata, scanpy, and pandas.

Check that the package imports:


python recast/test_import.py
Data
The representative example expects a directory of MOSTA h5ad files. The data are not shipped with this repository.

Key	File
A1	E14.5_E1S1.MOSTA.h5ad (a copy named E14.5_E1S1.MOSTA .h5ad, with a space before .h5ad, is also accepted)
A2	E14.5_E1S2.MOSTA.h5ad
B1	E16.5_E1S1.MOSTA.h5ad
B2	E16.5_E1S2.MOSTA.h5ad
--data-root should point at the folder that contains these files. The packaged example uses A2_B1, that is E14.5_E1S2.MOSTA.h5ad versus E16.5_E1S1.MOSTA.h5ad. Gene selection still reads all four slices and keeps the top 5000 genes by pooled raw counts.

Usage
Run the representative example:


python scripts/run_mosta_crossfit.py genes \
  --data-root /path/to/MOSTA/original
python scripts/run_mosta_crossfit.py run \
  --pair A2_B1 \
  --device cuda:0 \
  --data-root /path/to/MOSTA/original \
  --out-root ./experiments
run executes the steps in order: pair, folds, basis, observed, train and score for fold 1, train and score for fold 2, then XORTH. A step whose output already exists is skipped.

The same script also accepts the individual steps pair, folds, basis, observed, train, score, and xorth. train and score require --fold 1 or --fold 2.


python scripts/run_mosta_crossfit.py pairs --data-root /path/to/MOSTA/original
lists the pair names known to the script: A1_B1, A1_B2, A2_B1, and A2_B2. The example documented here is A2_B1.

Argument	Default	Meaning
--pair	A2_B1	Slice pair to run
--device	cuda:0	Torch device
--data-root	required	Folder with the MOSTA h5ad files
--out-root	./experiments	Output root
--fold	none	Fold index, required by train and score
--force-genes	off	Recompute the top-5000 gene list
Output
Results for the representative pair are written to:


experiments/mosta_e145_e165/crossfit_A2_B1_spenc_kl1e4_top5000/
The main files are pair.pkl, the fold checkpoints spenc_kl1e4_fold1.pt and spenc_kl1e4_fold2.pt, observed_xorth.csv, xorth.csv, and report.txt. Step logs are written under logs/.
