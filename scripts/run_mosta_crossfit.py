#!/usr/bin/env python
"""Two-fold XORTH on MOSTA E14.5 vs E16.5 with spenc_kl1e4 (A2_B1 recipe).

Example (pair used in the packaged experiment):
    python scripts/run_mosta_crossfit.py genes --data-root /path/to/MOSTA/original
    python scripts/run_mosta_crossfit.py run --pair A2_B1 --device cuda:0 \\
        --data-root /path/to/MOSTA/original --out-root ./experiments
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from counterfactual_spatial_cvae import recommend_batch_size  # noqa: E402
from counterfactual_spatial_cvae.preprocess import prepare_paired_anndata_hybrid  # noqa: E402
from recast.build import WARMUP_KL_BETA, build_spenc_kl1e4  # noqa: E402
from recast.spectral import _dense, _lib, laplacian_basis  # noqa: E402
from recast.xorth_score import coefs, cross_scores, design  # noqa: E402

VARIANT = "spenc_kl1e4"
TOP_N = 5000
SUBSAMPLE = 10000
SPLIT_SEED = 419
FOLD_SEEDS = {1: 42, 2: 43}
KS = (20, 50, 80)
BATCH = 64
OOM_EXIT = 75

RECON_W = 1.0
CROSS_RECON_W = 1.0
KL_WEIGHT = WARMUP_KL_BETA
LATENT_ALIGN_W = 1.0
COND_ADV_W = 0.3
WARMUP_EPOCHS = 200
ORACLE_EPOCHS = 80
LOSS_VERBOSE = True

CROSS_PAIRS = {
    "A1_B1": ("A1", "B1"),
    "A1_B2": ("A1", "B2"),
    "A2_B1": ("A2", "B1"),
    "A2_B2": ("A2", "B2"),
}
SUBSAMPLE_SEEDS = {"A1_B1": 0, "A1_B2": 1, "A2_B1": 2, "A2_B2": 3}

# Set in main via --data-root / --out-root
RAW: Path
OUT: Path
GENES_FILE: Path
GENES_META: Path
SLICES: dict
PAIR = "A2_B1"
CF: Path


def _configure(data_root: Path, out_root: Path, pair: str):
    global RAW, OUT, GENES_FILE, GENES_META, SLICES, PAIR, CF
    RAW = data_root
    OUT = out_root / "mosta_e145_e165"
    GENES_FILE = OUT / f"genes_top{TOP_N}.txt"
    GENES_META = OUT / f"genes_top{TOP_N}.json"
    # E14.5_E1S1 filename may contain a trailing space before .h5ad
    s1 = RAW / "E14.5_E1S1.MOSTA .h5ad"
    if not s1.exists():
        s1 = RAW / "E14.5_E1S1.MOSTA.h5ad"
    SLICES = {
        "A1": s1,
        "A2": RAW / "E14.5_E1S2.MOSTA.h5ad",
        "B1": RAW / "E16.5_E1S1.MOSTA.h5ad",
        "B2": RAW / "E16.5_E1S2.MOSTA.h5ad",
    }
    PAIR = pair
    CF = OUT / f"crossfit_{PAIR}_{VARIANT}_top{TOP_N}"


def _load_raw(key: str):
    path = SLICES[key]
    if not path.exists():
        raise FileNotFoundError(path)
    ad = sc.read_h5ad(path)
    ad.var_names = ad.var_names.astype(str)
    ad.obs_names = ad.obs_names.astype(str)
    return ad


def _count_tot(ad):
    if "count" in ad.layers:
        x = ad.layers["count"]
    elif "counts" in ad.layers:
        x = ad.layers["counts"]
    else:
        x = ad.X
    return np.asarray(x.sum(0)).ravel()


def shared_genes(force=False):
    if GENES_FILE.exists() and not force:
        genes = [g for g in GENES_FILE.read_text().splitlines() if g]
        print(f"[genes] reuse {len(genes)} from {GENES_FILE}", flush=True)
        return genes
    t0 = time.time()
    names = None
    tot = None
    per = {}
    for key in ("A1", "A2", "B1", "B2"):
        ad = _load_raw(key)
        g = [str(x) for x in ad.var_names]
        c = _count_tot(ad)
        per[key] = dict(n_spots=int(ad.n_obs), n_genes=int(ad.n_vars))
        if names is None:
            names, tot = g, c.astype(np.float64)
        else:
            if g != names:
                idx = {n: i for i, n in enumerate(names)}
                keep = [n for n in g if n in idx]
                if len(keep) < TOP_N:
                    raise RuntimeError(f"{key}: only {len(keep)} genes shared so far")
                ii = [idx[n] for n in keep]
                jj = [g.index(n) for n in keep]
                names = keep
                tot = tot[ii] + c[jj].astype(np.float64)
            else:
                tot += c.astype(np.float64)
        del ad
        gc.collect()
    order = np.argsort(-tot)[:TOP_N]
    genes = [names[i] for i in order]
    OUT.mkdir(parents=True, exist_ok=True)
    GENES_FILE.write_text("\n".join(genes) + "\n")
    GENES_META.write_text(json.dumps(dict(
        style="pooled_top_count", n_request=TOP_N, n_used=len(genes),
        slices={k: str(SLICES[k]) for k in SLICES}, per_slice=per,
        gene_file=str(GENES_FILE), minutes=(time.time() - t0) / 60,
    ), indent=2))
    print(f"[genes] top{TOP_N} pooled -> {GENES_FILE}", flush=True)
    return genes


def make_pair():
    cache = CF / "pair.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    ka, kb = CROSS_PAIRS[PAIR]
    genes = shared_genes()
    t0 = time.time()
    a_raw, b_raw = _load_raw(ka), _load_raw(kb)

    def restrict(ads):
        a, b = ads
        keep = [g for g in genes if g in a.var_names and g in b.var_names]
        if len(keep) != len(genes):
            raise RuntimeError(f"{PAIR}: {len(genes) - len(keep)} genes missing")
        return a[:, keep].copy(), b[:, keep].copy()

    missing = [g for g in genes if g not in a_raw.var_names or g not in b_raw.var_names]
    if missing:
        raise RuntimeError(f"{PAIR}: {len(missing)} genes missing from raw slices")
    _, _, ad0, ad1 = prepare_paired_anndata_hybrid(
        a_raw, b_raw,
        subsample_n_obs=SUBSAMPLE,
        subsample_random_state=SUBSAMPLE_SEEDS.get(PAIR, 0),
        copy=True, expr_weight=2.0, filter_genes=False, gene_filter_fn=restrict,
    )
    del a_raw, b_raw
    gc.collect()
    CF.mkdir(parents=True, exist_ok=True)
    (CF / "genes.txt").write_text("\n".join(list(ad0.var_names.astype(str))) + "\n")
    with open(cache, "wb") as fh:
        pickle.dump((ad0, ad1), fh, protocol=4)
    (CF / "pair.json").write_text(json.dumps(dict(
        pair=PAIR, kind="cross", a=ka, b=kb,
        a_file=str(SLICES[ka]), b_file=str(SLICES[kb]),
        variant=VARIANT, nA=int(ad0.n_obs), nB=int(ad1.n_obs),
        n_genes=int(ad0.n_vars), subsample=SUBSAMPLE,
        gene_filter=dict(style="pooled_top_count", n_request=TOP_N,
                         n_used=int(ad0.n_vars), gene_file=str(GENES_FILE)),
        minutes=(time.time() - t0) / 60,
    ), indent=2))
    print(f"[pair] {PAIR} {ad0.n_obs} vs {ad1.n_obs}, {ad0.n_vars} genes -> {cache}", flush=True)
    return ad0, ad1


def half(ad, counts):
    out = ad.copy()
    counts = sparse.csr_matrix(counts.astype(np.float32))
    lib = np.asarray(counts.sum(1)).ravel()
    ln = sparse.diags(np.where(lib > 0, 1e4 / np.maximum(lib, 1.0), 0.0)) @ counts
    ln = sparse.csr_matrix(ln)
    ln.data = np.log1p(ln.data)
    out.layers["count"] = counts
    out.layers["log_norm"] = ln.astype(np.float32)
    out.X = out.layers["log_norm"].copy()
    out.obs["library_size"] = lib
    return out


def make_folds():
    cache = CF / "folds.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    ad0, ad1 = make_pair()
    rng = np.random.default_rng(SPLIT_SEED)
    out = [[None, None], [None, None]]
    for j, ad in enumerate((ad0, ad1)):
        x = sparse.csr_matrix(ad.layers["count"])
        xi = np.rint(x.data)
        if np.abs(x.data - xi).max() > 1e-4:
            raise RuntimeError("count layer is not integer; binomial split needs raw counts")
        x.data = xi
        x = x.astype(np.int64)
        h1 = x.copy()
        h1.data = rng.binomial(x.data, 0.5)
        h2 = x - h1
        h1.eliminate_zeros()
        h2.eliminate_zeros()
        out[0][j], out[1][j] = half(ad, h1), half(ad, h2)
    CF.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    print(f"[folds] split seed {SPLIT_SEED}", flush=True)
    return out


def basis(device):
    f = CF / "basis.npz"
    if not f.exists():
        ad0, ad1 = make_pair()
        u = {}
        for side, ad in (("A", ad0), ("B", ad1)):
            xy = np.asarray(ad.obsm["spatial"])[:, :2]
            try:
                u[side] = laplacian_basis(xy, k_max=max(KS) + 1, device=device).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                u[side] = laplacian_basis(xy, k_max=max(KS) + 1, device="cpu").numpy()
            torch.cuda.empty_cache()
        CF.mkdir(parents=True, exist_ok=True)
        np.savez(f, **u)
        print(f"[basis] A {u['A'].shape} B {u['B'].shape}", flush=True)
    z = np.load(f)
    return {s: torch.as_tensor(z[s]) for s in ("A", "B")}


def _coefs(y0, y1, l0, l1, u, k, dev):
    x = design(u, k, y0.shape[0], dev)
    ya = torch.as_tensor(np.asarray(y0), dtype=torch.float64, device=dev)
    yb = torch.as_tensor(np.asarray(y1), dtype=torch.float64, device=dev)
    ca, cb = coefs(ya, yb, _lib(l0, dev).double(), _lib(l1, dev).double(), x)
    out = ca[:, 1:].cpu().numpy(), cb[:, 1:].cpu().numpy()
    del ya, yb, x, ca, cb
    torch.cuda.empty_cache()
    return out


def _cross(c1, c2, genes):
    cols = {}
    for k in KS:
        sc_ = cross_scores(*({key.rsplit("_K", 1)[0]: v for key, v in c.items() if key.endswith(f"_K{k}")}
                             for c in (c1, c2)))
        for name in ("XORTH", "XO", "XE", "ORTH1", "ORTH2"):
            cols[f"{name}_{k}"] = sc_[name]
    return pd.DataFrame(cols, index=pd.Index(genes, name="gene"))


def ckpt(fold):
    return CF / f"{VARIANT}_fold{fold}.pt"


def coef_path(fold):
    return CF / f"{VARIANT}_fold{fold}_coefs.npz"


def train(fold, device):
    pt = ckpt(fold)
    if pt.exists():
        print(f"[train] fold{fold} exists", flush=True)
        return
    a, b = make_folds()[fold - 1]
    seed = FOLD_SEEDS[fold]
    t0 = time.time()
    try:
        model, preset = build_spenc_kl1e4(a, b, device, seed)
        tc = preset.training
        tc.seed = seed
        tc.n_per_batch = recommend_batch_size(a.n_obs, b.n_obs, cap=BATCH)
        tc.recon_w = RECON_W
        tc.kl_weight = KL_WEIGHT
        tc.cross_recon_weight = CROSS_RECON_W
        tc.latent_align_weight = LATENT_ALIGN_W
        tc.cond_adv_weight = COND_ADV_W
        tc.verbose = LOSS_VERBOSE
        print(f"[train] fold{fold} batch={tc.n_per_batch} kl_beta={WARMUP_KL_BETA}", flush=True)
        hist_w = model.fit_oracle(tc, encoder_warmup_epochs=WARMUP_EPOCHS, oracle_epochs=0)
        hist_o = model.fit_oracle(tc, encoder_warmup_epochs=0, oracle_epochs=ORACLE_EPOCHS)
    except torch.cuda.OutOfMemoryError:
        print(f"[train] fold{fold} OOM", flush=True)
        sys.exit(OOM_EXIT)
    torch.save(model.state_dict(), pt)
    hist = {k: hist_w[k] + hist_o[k] for k in hist_w}
    pt.with_suffix(".history.json").write_text(json.dumps(hist))
    meta = dict(
        fold=fold, seed=seed, split_seed=SPLIT_SEED, variant=VARIANT, pair=PAIR,
        batch=int(tc.n_per_batch), device=device, minutes=(time.time() - t0) / 60,
        recon_w=float(tc.recon_w), cross_recon_weight=float(tc.cross_recon_weight),
        kl_weight=float(tc.kl_weight), warmup_kl_beta=float(WARMUP_KL_BETA),
        n_genes=int(a.n_vars), top_n=TOP_N,
        warmup_epochs=WARMUP_EPOCHS, oracle_epochs=ORACLE_EPOCHS,
    )
    pt.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[train] fold{fold} done {meta['minutes']:.1f} min", flush=True)


def score(fold, device):
    f = coef_path(fold)
    if f.exists():
        print(f"[score] fold{fold} exists", flush=True)
        return
    a, b = make_folds()[fold - 1]
    u = basis(device)
    try:
        model, _ = build_spenc_kl1e4(a, b, device, FOLD_SEEDS[fold])
        model.load_state_dict(torch.load(ckpt(fold), map_location=device))
        model.eval()
        with torch.no_grad():
            aa, ab_ = model.get_all_predictions(a, which_enc="A", batch_size=1024)
            ba, bb = model.get_all_predictions(b, which_enc="B", batch_size=1024)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        out = {}
        for side, (ad, y_a, y_b) in (("A", (a, aa, ab_)), ("B", (b, ba, bb))):
            lib = np.asarray(ad.obs["library_size"], float)
            for k in KS:
                out[f"{side}_condA_K{k}"], out[f"{side}_condB_K{k}"] = _coefs(
                    y_a, y_b, lib, lib, u[side], k, device)
    except torch.cuda.OutOfMemoryError:
        print(f"[score] fold{fold} OOM", flush=True)
        sys.exit(OOM_EXIT)
    np.savez_compressed(f, genes=np.array(list(a.var_names)), **out)
    print(f"[score] fold{fold}", flush=True)


def observed(device):
    f = CF / "observed_xorth.csv"
    if f.exists():
        print("[observed] exists", flush=True)
        return
    u = basis(device)
    cs = []
    try:
        for a, b in make_folds():
            xa, xb = _dense(a.layers["count"]), _dense(b.layers["count"])
            la = np.asarray(a.obs["library_size"], float)
            lb = np.asarray(b.obs["library_size"], float)
            m_ab = a.obs["pair_idx"].to_numpy().astype(int)
            m_ba = b.obs["pair_idx"].to_numpy().astype(int)
            c = {}
            for k in KS:
                c[f"A_condA_K{k}"], c[f"A_condB_K{k}"] = _coefs(
                    xa, xb[m_ab], la, lb[m_ab], u["A"], k, device)
                c[f"B_condA_K{k}"], c[f"B_condB_K{k}"] = _coefs(
                    xa[m_ba], xb, la[m_ba], lb, u["B"], k, device)
            cs.append(c)
            genes = list(a.var_names)
            del xa, xb
            gc.collect()
    except torch.cuda.OutOfMemoryError:
        print("[observed] OOM", flush=True)
        sys.exit(OOM_EXIT)
    _cross(*cs, genes).to_csv(f)
    print(f"[observed] {len(genes)} genes", flush=True)


def xorth():
    c1, c2 = (dict(np.load(coef_path(f), allow_pickle=True)) for f in (1, 2))
    g1, g2 = list(c1.pop("genes").astype(str)), list(c2.pop("genes").astype(str))
    if g1 != g2:
        raise RuntimeError("fold gene lists differ")
    t = _cross(c1, c2, g1)
    t.to_csv(CF / "xorth.csv")
    lines = [
        f"[xorth] {VARIANT} {PAIR}: {len(t)} genes, K = {KS}",
        f"share XO_50 < 0: {(t['XO_50'] < 0).mean():.3f}",
        "top 20 by XORTH_50:",
        t.sort_values("XORTH_50", ascending=False).head(20).round(4).to_string(),
    ]
    obs = CF / "observed_xorth.csv"
    if obs.exists():
        o = pd.read_csv(obs, index_col=0).reindex(t.index)
        lines.insert(1, "Spearman model vs observed XORTH: " + ", ".join(
            f"K{k} {t[f'XORTH_{k}'].corr(o[f'XORTH_{k}'], method='spearman'):.3f}" for k in KS))
    text = "\n".join(lines)
    (CF / "report.txt").write_text(text + "\n")
    print(text, flush=True)


STEPS = [
    ("pair", None, lambda: (CF / "pair.pkl").exists()),
    ("folds", None, lambda: (CF / "folds.pkl").exists()),
    ("basis", None, lambda: (CF / "basis.npz").exists()),
    ("observed", None, lambda: (CF / "observed_xorth.csv").exists()),
    ("train", 1, lambda: ckpt(1).exists()),
    ("score", 1, lambda: coef_path(1).exists()),
    ("train", 2, lambda: ckpt(2).exists()),
    ("score", 2, lambda: coef_path(2).exists()),
    ("xorth", None, lambda: (CF / "xorth.csv").exists()),
]


def run(device, max_oom=3, wait_s=1800):
    shared_genes()
    log = CF / "logs"
    log.mkdir(parents=True, exist_ok=True)
    env = dict(__import__("os").environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    for kind, fold, done in STEPS:
        tag = kind if fold is None else f"{kind}{fold}"
        oom = 0
        while not done():
            cmd = [sys.executable, "-W", "ignore", "-u", str(Path(__file__).resolve()),
                   kind, "--pair", PAIR, "--device", device,
                   "--data-root", str(RAW), "--out-root", str(OUT.parent)]
            if fold is not None:
                cmd += ["--fold", str(fold)]
            print(f"[run] {PAIR} {tag} on {device}", flush=True)
            with open(log / f"{tag}.log", "a") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env)
            if rc == OOM_EXIT and oom + 1 < max_oom:
                oom += 1
                time.sleep(wait_s)
            elif rc != 0:
                print(f"[run] {tag} failed exit {rc}; see logs/{tag}.log", flush=True)
                sys.exit(1)
    print(f"[run] {PAIR} done", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["genes", "pairs", "run", "pair", "folds", "basis",
                                   "observed", "train", "score", "xorth"])
    p.add_argument("--pair", default="A2_B1", choices=sorted(CROSS_PAIRS))
    p.add_argument("--fold", type=int, choices=(1, 2))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", type=Path, required=True,
                   help="Directory with E14.5_*.MOSTA.h5ad / E16.5_*.MOSTA.h5ad")
    p.add_argument("--out-root", type=Path, default=ROOT / "experiments")
    p.add_argument("--force-genes", action="store_true")
    args = p.parse_args()
    _configure(args.data_root, args.out_root, args.pair)
    if args.cmd == "pairs":
        print("\n".join(sorted(CROSS_PAIRS)))
        return
    if args.cmd == "genes":
        shared_genes(force=args.force_genes)
        return
    if args.cmd in ("train", "score") and args.fold is None:
        p.error("--fold is required for train / score")
    if args.cmd == "run":
        run(args.device)
    elif args.cmd == "pair":
        make_pair()
    elif args.cmd == "folds":
        make_folds()
    elif args.cmd == "basis":
        basis(args.device)
    elif args.cmd == "observed":
        observed(args.device)
    elif args.cmd == "train":
        train(args.fold, args.device)
    elif args.cmd == "score":
        score(args.fold, args.device)
    else:
        xorth()


if __name__ == "__main__":
    main()
