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
  7. Print both PCA results side-by-side for comparison.

Prerequisites:
  - `data/cleaned/STELLARHOSTS.csv` must be the output of the updated
    `src/data-scripts/stellarhost_data_clean.py` (numerical columns only).
  - All τ-included features must be present in `BOUNDS.bounds` in
    `src/utils/datamatrix.py`.
"""
#%%
import numpy as np

import src.utils.pca as PCA
from src.utils.datamatrix import STELLARHOSTS, BOUNDS
from src.utils.impute     import SWRF_Impute

#%%
# ---- Hyperparameters ----
TAU            = 0.60      # missingness threshold for the feature subset
SEED           = 10025734

# SWRF chain config (matches validation: 5 chains × 4 post-burn-in matrices = 20)
N_CHAINS       = 5
N_ITERS        = 4         # per chain
DRAWS_PER_ITER = 3         # per chain
BURN_IN        = 8         # post-burn-in matrices per chain = N_ITERS*DRAWS_PER_ITER - BURN_IN
N_TREES        = 30
MAX_DEPTH      = 10

#%%
# ---- Load + report missingness ----
sh             = STELLARHOSTS()
features       = sh.feature_names(TAU)
X              = sh.X(TAU)
N, P           = X.shape

print(f"τ = {TAU:.2f}: {N} hosts × {P} features")
print(f"features: {features}\n")

print(f"{'feature':<20}  {'% missing':>10}")
for f in features:
  print(f"  {f:<18}  {sh.percent_missing[f] * 100:>9.2f}%")

# Total-missingness summary, two views.
#   naive : what an RSHM-blind observer measures on the dataset they have
#   RSHM-implied : the true generative missingness budget if this dataset were
#                  itself a product of RSHM. RSHM splits its budget p across
#                  row-deletion (pN/2 rows dropped) and cell-masking (pNP/2
#                  cells nulled in survivors), so an observer sees a visible
#                  rate r = p/(2-p); inverting gives p = 2r/(1+r). The
#                  observer always under-estimates the true rate because the
#                  deleted rows aren't in the visible catalog at all.
n_nan_cells     = int(np.isnan(X).sum())
naive_total     = n_nan_cells / X.size
rshm_implied    = 2 * naive_total / (1 + naive_total)
n_complete      = int(np.isfinite(X).all(axis=1).sum())
implied_dropped = int(round(rshm_implied * N / 2))         # pN/2 hosts implicitly missing

print(f"\nTotal missingness")
print(f"  naive cell-level (observed)     : {naive_total  * 100:>6.2f}%   ({n_nan_cells} of {X.size} cells)")
print(f"  RSHM-implied generative rate    : {rshm_implied * 100:>6.2f}%   (≈ {implied_dropped} hosts implicitly missing if catalog ⊂ RSHM)")
print(f"  complete-case rows              : {n_complete}")

#%%
# ---- Build bounds_list with explicit feature lookup ----
bounds        = BOUNDS()
unknown_feats = [f for f in features if f not in bounds.bounds]
if unknown_feats:
  raise KeyError(
    f"Features missing from BOUNDS.bounds: {unknown_feats}. "
    f"Add them (or pass (None, None) for explicit no-bound) to "
    f"src/utils/datamatrix.py:BOUNDS before running PCA."
  )
bounds_list   = [bounds.bounds[f] for f in features]

#%%
# ---- §6.2: Complete-case PCA ----
print(f"\n{'='*66}\n  §6.2  Complete-case PCA  (N={n_complete}, P={P})\n{'='*66}")
if n_complete < 2:
  print(f"Only {n_complete} complete rows — skipping (need ≥2 for covariance).")
else:
  X_complete = X[np.isfinite(X).all(axis=1)]
  eigvals_cc, eigvecs_cc = PCA.RunPCA(X_complete)
  PCA.printPCs(eigvals_cc, eigvecs_cc, features)

#%%
# ---- §6.3: SWRF-imputed Rubin-pooled PCA ----
print(f"\n{'='*66}\n  §6.3  SWRF-imputed Rubin-pooled PCA  (N={N}, P={P})\n{'='*66}")
master_rng     = np.random.default_rng(SEED)
all_eigvals    = []
all_eigvecs    = []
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
    eigvals_i, eigvecs_i = PCA.RunPCA(X_imp)
    all_eigvals.append(eigvals_i)
    all_eigvecs.append(eigvecs_i)
print(f"Pooled {total_snapshots} imputations from {N_CHAINS} chains × {chain.shape[0]} post-burn-in snapshots each")

eigvals_mean, eigvals_std, eigvecs_mean, eigvecs_std, explained_mean, explained_std = (
  PCA.RubinPool(all_eigvals, all_eigvecs)
)
PCA.printPooledPCs(
  eigvals_mean, eigvals_std,
  eigvecs_mean, eigvecs_std,
  explained_mean, explained_std,
  features,
)

# %%
