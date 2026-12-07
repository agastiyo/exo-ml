"""
STELLARHOSTS PCA with MICE imputation — parallel to stellarhost_PCA.py but
replacing SWRF with canonical MICE (statsmodels, OLS + PMM, k_pmm=20).

Runs across all five τ levels and writes paper_c/output/pca/{tau}_mice.txt.

Workflow per τ:
  1. Load cleaned STELLARHOSTS catalog at the chosen τ.
  2. Report per-feature missingness and RSHM-implied rate (identical to
     the SWRF report — shared header for direct comparison).
  3. Run complete-case PCA.
  4. Standardize the incomplete matrix with NaN-aware z-scoring, run
     MICE (5 chains × 4 post-burn-in snapshots = 20 imputations),
     un-standardize the ensemble, then Rubin-pool PCA across imputations.
  5. Write report to paper_c/output/pca/{tau}_mice.txt.

MICE config (matches validation exactly):
  5 chains, 10 burn-in Gibbs cycles, 1-cycle thinning → 4 snapshots/chain.
"""
#%%
import os
from datetime import date

import numpy as np
import pandas as pd
from statsmodels.imputation import mice as smm

import paper_c.pca as PCA
from src.data import STELLARHOSTS

# ---- Hyperparameters ----
TAU_VALUES     = [0.40, 0.50, 0.60, 0.70, 0.80]
SEED           = 10025734

N_CHAINS       = 5
BURN_IN_ITERS  = 10    # Gibbs cycles discarded per chain (matches validation MAX_ITER)
SNAPS_PER_CHAIN = 4    # post-burn-in snapshots per chain → 20 total imputations
THINNING       = 1     # Gibbs cycles between snapshots

W = 72  # report width

# ---- Formatting helpers (identical to stellarhost_PCA.py) ----

def _rule(double=False):
    return ('═' if double else '─') * W

def _section(title, double=False):
    bar = _rule(double)
    return f"\n{bar}\n  {title}\n{bar}"

def _eigval_table_cc(eigvals):
    lines = [
        f"\n  {'PC':>4}  {'Eigenvalue':>12}  {'Explained':>10}  {'Cumulative':>10}",
        f"  {'─'*4}  {'─'*12}  {'─'*10}  {'─'*10}",
    ]
    tot = eigvals.sum()
    cum = 0.0
    for k, ev in enumerate(eigvals):
        exp = ev / tot
        cum += exp
        lines.append(f"  {k+1:>4}  {ev:>12.4f}  {exp:>9.4%}  {cum:>9.4%}")
    return '\n'.join(lines)

def _eigval_table_pooled(eigvals_mean, eigvals_std, explained_mean, explained_std):
    lines = [
        f"\n  {'PC':>4}  {'Eigenvalue':>12}  {'± Std':>8}  {'Explained':>10}  {'± Std':>8}  {'Cumulative':>10}",
        f"  {'─'*4}  {'─'*12}  {'─'*8}  {'─'*10}  {'─'*8}  {'─'*10}",
    ]
    cum = 0.0
    for k in range(len(eigvals_mean)):
        cum += explained_mean[k]
        lines.append(
            f"  {k+1:>4}  {eigvals_mean[k]:>12.4f}  {eigvals_std[k]:>8.4f}"
            f"  {explained_mean[k]:>9.4%}  {explained_std[k]:>7.4%}  {cum:>9.4%}"
        )
    return '\n'.join(lines)

def _loading_block_cc(k, eigval, exp_var, loadings, feature_names):
    header = (
        f"\n  PC {k+1}  "
        f"(eigenvalue = {eigval:.4f},  explained = {exp_var:.4%})\n"
        f"  {'─'*42}\n"
        f"  {'Feature':<22}  {'Loading':>10}\n"
        f"  {'─'*22}  {'─'*10}"
    )
    rows = [f"  {feat:<22}  {val:>10.4f}" for feat, val in zip(feature_names, loadings)]
    return header + '\n' + '\n'.join(rows)

def _loading_block_pooled(k, eigval, eigval_std, exp_var, exp_var_std,
                           loadings, loadings_std, feature_names):
    header = (
        f"\n  PC {k+1}  "
        f"(eigenvalue = {eigval:.4f} ± {eigval_std:.4f},  "
        f"explained = {exp_var:.4%} ± {exp_var_std:.4%})\n"
        f"  {'─'*54}\n"
        f"  {'Feature':<22}  {'Loading':>10}  {'± Std':>10}\n"
        f"  {'─'*22}  {'─'*10}  {'─'*10}"
    )
    rows = [
        f"  {feat:<22}  {val:>10.4f}  {std:>10.4f}"
        for feat, val, std in zip(feature_names, loadings, loadings_std)
    ]
    return header + '\n' + '\n'.join(rows)

# ---- MICE imputer ----

def _run_mice(X_masked_std, rng):
    """
    Run canonical MICE on a z-scored incomplete matrix.
    Returns an ensemble array of shape (N_CHAINS * SNAPS_PER_CHAIN, N, P)
    in standardized space.
    """
    cols     = [f"f{i}" for i in range(X_masked_std.shape[1])]
    matrices = []
    for c in range(N_CHAINS):
        np.random.seed(int(rng.integers(0, 2**31)))
        md = smm.MICEData(pd.DataFrame(X_masked_std, columns=cols))
        md.update_all(n_iter=BURN_IN_ITERS)              # burn-in
        for _ in range(SNAPS_PER_CHAIN):
            md.update_all(n_iter=THINNING)               # one Gibbs step between snapshots
            matrices.append(md.data.values.copy())
    return np.stack(matrices, axis=0)  # (K, N, P)

# ---- Main loop ----

master_rng = np.random.default_rng(SEED)
sh         = STELLARHOSTS()

for TAU in TAU_VALUES:
    print(f"\n{'='*60}")
    print(f"  Running τ = {TAU:.2f}")
    print(f"{'='*60}")

    features = sh.feature_names(TAU)
    X        = sh.X(TAU)
    N, P     = X.shape

    # Missingness statistics
    n_nan_cells  = int(np.isnan(X).sum())
    naive_total  = n_nan_cells / X.size
    rshm_implied = 2 * naive_total / (1 + naive_total)
    n_complete   = int(np.isfinite(X).all(axis=1).sum())
    implied_dropped = int(round(rshm_implied * N / 2))

    out = []

    # Header
    out.append(_rule(double=True))
    out.append(f"  STELLARHOSTS PCA REPORT (MICE IMPUTATION)")
    out.append(f"  τ = {TAU:.2f}  |  {date.today()}")
    out.append(_rule(double=True))

    out.append(f"\nDATASET")
    out.append(f"  Hosts    : {N}")
    out.append(f"  Features : {P}")
    out.append(f"  Names    : {', '.join(features)}")

    out.append(_section("MISSINGNESS"))
    out.append(f"\n  {'Feature':<22}  {'% Missing':>10}")
    out.append(f"  {'─'*22}  {'─'*10}")
    for f in features:
        out.append(f"  {f:<22}  {sh.percent_missing[f] * 100:>9.2f}%")
    out.append(f"\n  Observed cell-level rate      : {naive_total  * 100:>6.2f}%  ({n_nan_cells} / {X.size} cells)")
    out.append(f"  RSHM-implied generative rate  : {rshm_implied * 100:>6.2f}%  (≈ {implied_dropped} hosts implicitly missing)")
    out.append(f"  Complete-case rows            : {n_complete}")

    # §6.2 Complete-case PCA
    out.append(_section(f"§6.2  COMPLETE-CASE PCA  (N={n_complete}, P={P})", double=True))
    if n_complete < 2:
        out.append(f"\n  Only {n_complete} complete row(s) — skipping.")
    else:
        X_cc = X[np.isfinite(X).all(axis=1)]
        eigvals_cc, eigvecs_cc = PCA.RunPCA(X_cc)
        out.append(_eigval_table_cc(eigvals_cc))
        out.append(f"\n  LOADINGS")
        tot = eigvals_cc.sum()
        for k in range(P):
            out.append(_loading_block_cc(
                k, eigvals_cc[k], eigvals_cc[k] / tot, eigvecs_cc[:, k], features
            ))

    # §6.3 MICE-imputed Rubin-pooled PCA
    print(f"  Running MICE ({N_CHAINS} chains × {SNAPS_PER_CHAIN} snapshots)...")

    # NaN-aware z-score
    col_mean = np.nanmean(X, axis=0)
    col_std  = np.nanstd(X, axis=0)
    col_std  = np.where(col_std < 1e-8, 1.0, col_std)
    X_std    = (X - col_mean) / col_std

    sub_rng  = np.random.default_rng(master_rng.integers(0, 2**31))
    ensemble_std = _run_mice(X_std, sub_rng)   # (K, N, P) in z-score space

    # Un-standardize → raw scale, then RunPCA on each imputation
    ensemble_raw = ensemble_std * col_std + col_mean   # broadcast (K, N, P)
    K_total      = ensemble_raw.shape[0]

    all_eigvals = []
    all_eigvecs = []
    for X_imp in ensemble_raw:
        ev, evec = PCA.RunPCA(X_imp)
        all_eigvals.append(ev)
        all_eigvecs.append(evec)

    K_per_chain = K_total // N_CHAINS
    out.append(_section(
        f"§6.3  MICE-IMPUTED RUBIN-POOLED PCA  (N={N}, P={P})", double=True
    ))
    out.append(f"\n  Pooled {K_total} imputations  ({N_CHAINS} chains × {K_per_chain} post-burn-in snapshots each)")

    eigvals_mean, eigvals_std, eigvecs_mean, eigvecs_std, explained_mean, explained_std = (
        PCA.RubinPool(all_eigvals, all_eigvecs)
    )

    out.append(_eigval_table_pooled(eigvals_mean, eigvals_std, explained_mean, explained_std))
    out.append(f"\n  LOADINGS")
    for k in range(P):
        out.append(_loading_block_pooled(
            k,
            eigvals_mean[k], eigvals_std[k],
            explained_mean[k], explained_std[k],
            eigvecs_mean[:, k], eigvecs_std[:, k],
            features,
        ))

    out.append(f"\n{_rule(double=True)}\n")

    report   = '\n'.join(out)
    out_dir  = "paper_c/output/pca"
    out_path = os.path.join(out_dir, f"{TAU:.2f}_mice.txt")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'w') as fh:
        fh.write(report)

    print(f"  Done → {out_path}")

print("\nAll τ levels complete.")
# %%
