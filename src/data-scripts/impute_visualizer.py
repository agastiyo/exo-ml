"""
Visualize the SWRF imputation chain structure on real STELLARHOSTS.

For each feature, produces a (N_CHAINS × 2) grid of small subplots:
  - Column 0: distribution of the chain's INITIAL imputed values
              (the bound-aware init from SWRF_Impute, before any Gibbs iter)
  - Column 1: distribution of the chain's FINAL post-burn-in imputed values
              (the last snapshot in that chain's post-burn-in trace)
plus one large bottom panel: the cell-wise mean of all
N_CHAINS × draws-per-chain imputations (the pooled point estimate).
Observed values are overlaid in every subplot as ground-truth reference.

Useful for catching: per-chain init bias, chain mixing (initial vs final
should differ if the RFs are doing real work), inter-chain mode separation
(if chain finals disagree, multi-chain pooling is doing useful work), and
the bound-respecting behavior of SWRF (no imputed values outside bounds).

Uses the same multi-chain scheme as the validation harness:
  N_CHAINS = 5, n_iters=4, draws_per_iter=3, burn_in=8 per chain
  → 4 post-burn-in matrices per chain × 5 chains = 20 total imputations.
"""
#%%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from src.utils.datamatrix import STELLARHOSTS, BOUNDS
from src.utils.impute     import SWRF_Impute

#%%
# ---- Hyperparameters (match stellarhost_PCA.py / validation harness) ----
TAU            = 0.70
SEED           = 10025734
N_CHAINS       = 5
N_ITERS        = 4         # per chain
DRAWS_PER_ITER = 3         # per chain
BURN_IN        = 8         # post-burn-in matrices per chain = N_ITERS*DRAWS_PER_ITER - BURN_IN = 4
N_TREES        = 30
MAX_DEPTH      = 10
HIST_BINS      = 50

#%%
# ---- Load + report ----
sh        = STELLARHOSTS()
features  = sh.feature_names(TAU)
X         = sh.X(TAU)
N, P      = X.shape
nan_mask  = np.isnan(X)

print(f"τ={TAU:.2f}: {N} hosts × {P} features")
print(f"features: {features}")

#%%
# ---- Build bounds_list with explicit per-feature lookup (same as PCA script) ----
bounds       = BOUNDS()
unknown_feat = [f for f in features if f not in bounds.bounds]
if unknown_feat:
  raise KeyError(
    f"Features missing from BOUNDS.bounds: {unknown_feat}. "
    f"Add them (or pass (None, None) for explicit no-bound) to src/utils/datamatrix.py:BOUNDS."
  )
bounds_list  = [bounds.bounds[f] for f in features]

#%%
# ---- Initial-distribution helper ----
# Mirrors the initialization block of src/utils/impute.py:SWRF_Impute exactly.
# Kept in this file (rather than imported) to avoid touching the frozen
# algorithm signature just for visualization.
def _init_swrf_matrix(X, bounds_list, rng):
  X = X.copy()
  for p in range(X.shape[1]):
    nan_rows = np.isnan(X[:, p])
    if not nan_rows.any():
      continue
    lo, hi = bounds_list[p]
    obs    = X[~nan_rows, p]
    mean   = float(np.mean(obs))
    std    = float(np.std(obs))
    if lo is not None and hi is not None:
      X[nan_rows, p] = rng.uniform(lo, hi, nan_rows.sum())
    elif lo is not None:
      X[nan_rows, p] = rng.uniform(lo, mean + (mean - lo), nan_rows.sum())
    elif hi is not None:
      X[nan_rows, p] = rng.uniform(mean - (hi - mean), hi, nan_rows.sum())
    else:
      X[nan_rows, p] = rng.normal(mean, std if std > 0 else 1, nan_rows.sum())
  return X

#%%
# ---- Run multi-chain SWRF; collect initials + finals + full ensemble ----
master_rng = np.random.default_rng(SEED)
initials   = []   # one matrix per chain: state after init, before any Gibbs iter
finals     = []   # one matrix per chain: last post-burn-in snapshot
ensemble   = []   # all N_CHAINS × 4 post-burn-in matrices

for c in range(N_CHAINS):
  chain_seed = int(master_rng.integers(0, 2**31))
  # Initial state: reproduce SWRF's init step using a fresh RNG seeded the
  # same way SWRF would seed its own. Independent of the chain's own RNG so
  # the chain dynamics are unaffected by this visualization.
  initials.append(_init_swrf_matrix(X, bounds_list, np.random.default_rng(chain_seed)))
  # Chain itself: same seed → SWRF re-initializes (matches initials[c]) and
  # then runs the Gibbs chain to completion.
  chain = SWRF_Impute(
    X, bounds_list,
    n_iters=N_ITERS, draws_per_iter=DRAWS_PER_ITER, burn_in=BURN_IN,
    n_trees=N_TREES, max_depth=MAX_DEPTH,
    rng=np.random.default_rng(chain_seed),
  )
  finals.append(chain[-1])   # last post-burn-in snapshot = chain's final state
  ensemble.extend(chain)

ensemble_mean = np.mean(np.stack(ensemble), axis=0)
print(f"Collected {len(initials)} chain initializations, "
      f"{len(finals)} chain finals, {len(ensemble)} ensemble members")

#%%
# ---- Per-feature plots ----
for f_idx, fname in enumerate(features):
  is_nan_col = nan_mask[:, f_idx]
  if not is_nan_col.any():
    print(f"[{fname}] no missing cells — skipping plot")
    continue
  observed = X[~is_nan_col, f_idx]

  # Common x-range across all panels so chains and the mean are visually comparable.
  all_imputed_vals = np.concatenate([
    *[mat[is_nan_col, f_idx] for mat in initials],
    *[mat[is_nan_col, f_idx] for mat in finals],
    ensemble_mean[is_nan_col, f_idx],
  ])
  combined = np.concatenate([observed, all_imputed_vals])
  x_lo, x_hi = np.percentile(combined, [0.5, 99.5])
  bins = np.linspace(x_lo, x_hi, HIST_BINS + 1)

  fig = plt.figure(figsize=(11, 2.0 * N_CHAINS + 3))
  gs  = GridSpec(
    N_CHAINS + 1, 2, figure=fig,
    height_ratios=[1] * N_CHAINS + [2.0],
    hspace=0.6, wspace=0.25,
  )

  for c in range(N_CHAINS):
    # Initial (column 0)
    ax_i = fig.add_subplot(gs[c, 0])
    ax_i.hist(observed,                       bins=bins, alpha=0.40, density=True, color='steelblue', label='Observed')
    ax_i.hist(initials[c][is_nan_col, f_idx], bins=bins, alpha=0.55, density=True, color='orange',    label='Initial')
    ax_i.set_xlim(x_lo, x_hi)
    ax_i.set_title(f'Chain {c+1} — initial', fontsize=9)
    if c == 0:
      ax_i.legend(fontsize=8, loc='upper right')

    # Final (column 1)
    ax_f = fig.add_subplot(gs[c, 1])
    ax_f.hist(observed,                     bins=bins, alpha=0.40, density=True, color='steelblue', label='Observed')
    ax_f.hist(finals[c][is_nan_col, f_idx], bins=bins, alpha=0.55, density=True, color='darkred',   label='Final')
    ax_f.set_xlim(x_lo, x_hi)
    ax_f.set_title(f'Chain {c+1} — final', fontsize=9)
    if c == 0:
      ax_f.legend(fontsize=8, loc='upper right')

  # Pooled-mean panel (spans both columns)
  ax_m = fig.add_subplot(gs[N_CHAINS, :])
  ax_m.hist(observed,                          bins=bins, alpha=0.40, density=True, color='steelblue', label=f'Observed (n={observed.size})')
  ax_m.hist(ensemble_mean[is_nan_col, f_idx],  bins=bins, alpha=0.55, density=True, color='darkgreen', label=f'Pooled mean of {len(ensemble)} imputations (n={int(is_nan_col.sum())})')
  ax_m.set_xlim(x_lo, x_hi)
  ax_m.set_xlabel('Value')
  ax_m.set_ylabel('Density')
  ax_m.set_title(f'Pooled cell-wise mean across all {len(ensemble)} imputations',
                 fontsize=10, fontweight='bold')
  ax_m.legend(fontsize=9, loc='upper right')

  fig.suptitle(f'Feature: {fname}    ({int(is_nan_col.sum())} of {N} cells imputed)',
               fontsize=12, fontweight='bold')
  plt.show()

# %%
