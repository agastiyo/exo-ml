"""
Combined STELLARHOSTS PCA script — §6.2 (complete-case) and §6.3 (SWRF-imputed,
Rubin-pooled) of the SWRF-Impute paper, in one place.

Workflow:
  1. Load the cleaned STELLARHOSTS catalog at user-chosen τ (missingness threshold).
  2. Report per-feature missingness, naive cell-level missingness, and the
     RSHM-style row-level missingness (the fraction of rows that have ≥1 NaN —
     i.e., that would be dropped under a complete-case analysis).
  3. Run complete-case PCA if any complete rows exist.
  4. Build the per-feature bounds list with explicit lookup against BOUNDS; raise
     if any τ-included feature lacks a registered bound.
  5. Impute with SWRF using the same multi-chain scheme as validation
     (5 chains × 4 post-burn-in matrices = 20 imputations by default).
  6. Run PCA on each imputed matrix; Rubin-pool eigenvalues, eigenvectors, and
     explained-variance ratios across the ensemble.
  7. Write a unified, human-readable report to output/pca/{tau}.txt.

Prerequisites:
  - `data/cleaned/STELLARHOSTS.csv` must be the output of the updated
    `src/data-scripts/stellarhost_data_clean.py` (numerical columns only).
  - All τ-included features must be present in `BOUNDS.bounds` in
    `src/utils/datamatrix.py`.
"""
#%%
import os
from datetime import date

import numpy as np

import src.utils.pca as PCA
from src.utils.datamatrix import STELLARHOSTS, BOUNDS
from src.utils.impute     import SWRF_Impute

# ---- Hyperparameters ----
TAU            = 0.80      # missingness threshold for the feature subset
SEED           = 10025734

# SWRF chain config (matches validation: 5 chains × 4 post-burn-in matrices = 20)
N_CHAINS       = 5
N_ITERS        = 4         # per chain
DRAWS_PER_ITER = 3         # per chain
BURN_IN        = 8         # post-burn-in matrices per chain = N_ITERS*DRAWS_PER_ITER - BURN_IN
N_TREES        = 30
MAX_DEPTH      = 10

# ---- Report width ----
W = 72

# ---- Formatting helpers ----

def _rule(double=False):
    return ('═' if double else '─') * W

def _section(title, double=False):
    bar = _rule(double)
    return f"\n{bar}\n  {title}\n{bar}"

def _eigval_table_cc(eigvals):
    """Eigenvalue summary table for the complete-case (point estimates only)."""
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
    """Eigenvalue summary table for the pooled case (mean ± std)."""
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
    """Single PC loading block for complete-case (no uncertainty)."""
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
    """Single PC loading block for pooled PCA (mean ± std)."""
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

# ---- Load data ----
sh       = STELLARHOSTS()
features = sh.feature_names(TAU)
X        = sh.X(TAU)
N, P     = X.shape

# ---- Missingness statistics ----
n_nan_cells     = int(np.isnan(X).sum())
naive_total     = n_nan_cells / X.size
rshm_implied    = 2 * naive_total / (1 + naive_total)
n_complete      = int(np.isfinite(X).all(axis=1).sum())
implied_dropped = int(round(rshm_implied * N / 2))

# ---- Build bounds list (validate all features have registered bounds) ----
bounds        = BOUNDS()
unknown_feats = [f for f in features if f not in bounds.bounds]
if unknown_feats:
    raise KeyError(
        f"Features missing from BOUNDS.bounds: {unknown_feats}. "
        f"Add them (or pass (None, None) for explicit no-bound) to "
        f"src/utils/datamatrix.py:BOUNDS before running PCA."
    )
bounds_list = [bounds.bounds[f] for f in features]

# ---- Assemble report ----
out = []

# Header
out.append(_rule(double=True))
out.append(f"  STELLARHOSTS PCA REPORT")
out.append(f"  τ = {TAU:.2f}  |  {date.today()}")
out.append(_rule(double=True))

# Dataset summary
out.append(f"\nDATASET")
out.append(f"  Hosts    : {N}")
out.append(f"  Features : {P}")
out.append(f"  Names    : {', '.join(features)}")

# Missingness table
out.append(_section("MISSINGNESS"))
out.append(f"\n  {'Feature':<22}  {'% Missing':>10}")
out.append(f"  {'─'*22}  {'─'*10}")
for f in features:
    out.append(f"  {f:<22}  {sh.percent_missing[f] * 100:>9.2f}%")
out.append(f"\n  Observed cell-level rate      : {naive_total  * 100:>6.2f}%  ({n_nan_cells} / {X.size} cells)")
out.append(f"  RSHM-implied generative rate  : {rshm_implied * 100:>6.2f}%  (≈ {implied_dropped} hosts implicitly missing)")
out.append(f"  Complete-case rows            : {n_complete}")

# ---- §6.2: Complete-case PCA ----
out.append(_section(f"§6.2  COMPLETE-CASE PCA  (N={n_complete}, P={P})", double=True))

if n_complete < 2:
    out.append(f"\n  Only {n_complete} complete row(s) — skipping (need ≥2 for covariance).")
else:
    X_complete = X[np.isfinite(X).all(axis=1)]
    eigvals_cc, eigvecs_cc = PCA.RunPCA(X_complete)

    out.append(_eigval_table_cc(eigvals_cc))

    out.append(f"\n  LOADINGS")
    tot = eigvals_cc.sum()
    for k in range(P):
        out.append(_loading_block_cc(
            k, eigvals_cc[k], eigvals_cc[k] / tot, eigvecs_cc[:, k], features
        ))

# ---- §6.3: SWRF-imputed Rubin-pooled PCA ----
master_rng      = np.random.default_rng(SEED)
all_eigvals     = []
all_eigvecs     = []
total_snapshots = 0

for c in range(N_CHAINS):
    sub_rng = np.random.default_rng(master_rng.integers(0, 2**31))
    chain   = SWRF_Impute(
        X, bounds_list,
        n_iters=N_ITERS, draws_per_iter=DRAWS_PER_ITER, burn_in=BURN_IN,
        n_trees=N_TREES, max_depth=MAX_DEPTH, rng=sub_rng,
    )
    total_snapshots += chain.shape[0]
    for X_imp in chain:
        ev, evec = PCA.RunPCA(X_imp)
        all_eigvals.append(ev)
        all_eigvecs.append(evec)

snaps_per_chain = total_snapshots // N_CHAINS
out.append(_section(
    f"§6.3  SWRF-IMPUTED RUBIN-POOLED PCA  (N={N}, P={P})", double=True
))
out.append(f"\n  Pooled {total_snapshots} imputations  ({N_CHAINS} chains × {snaps_per_chain} post-burn-in snapshots each)")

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

# ---- Write report ----
report   = '\n'.join(out)
out_dir  = "output/pca"
out_path = os.path.join(out_dir, f"{TAU:.2f}.txt")

os.makedirs(out_dir, exist_ok=True)
with open(out_path, 'w') as fh:
    fh.write(report)

print(report)
print(f"\nReport written → {out_path}")

# %%
