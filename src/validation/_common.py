"""
Common validation harness for the SWRF-Impute paper.

Every imputer consumes a commonly-standardized data matrix and is unstandardized
commonly after, so observed cells round-trip exactly via (X-mu)/sigma * sigma + mu = X.
Mask construction is driven by an independent SeedSequence stream, so the
(iteration j, prop_missing) test dataset is reproducible and identical across
all methods within a pair, while differing across pairs.

Two public entry points:
  run_validation        - cell-level mechanisms (MCAR/MAR/MNAR). Full metric
                          suite: RMSE, eigenvalue log-L2, Procrustes, IQR
                          coverage for stochastic methods.
  run_validation_rshm   - row-deletion mechanism. RSHM masks delete rows, so
                          per-cell ground truth and IQR coverage are not
                          defined; only eigenvalue log-L2 and Procrustes
                          (computed against the full-population truth) are
                          reported.
"""
import numpy as np
import os
import pandas as pd
from datetime import datetime
from scipy.linalg import orthogonal_procrustes
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 - side-effect import enables IterativeImputer below
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from statsmodels.imputation import mice as smm

from src.utils.impute   import SWRF_Impute
from src.utils.knnxkde  import KNNxKDE
import src.utils.pca    as PCA

# ---------------------------------------------------------------------------
# Method registry

METHOD_NAMES       = ["Mean", "Median", "KNN", "MICE", "MissForest", "kNNxKDE", "SWRF-Impute"]
STOCHASTIC_METHODS = ["MICE", "SWRF-Impute", "kNNxKDE"]   # posterior samplers - IQR coverage computed

# Shared hyperparameters
N_DRAWS_KKDE  = 20   # match MICE n_runs (and SWRF post-burn-in size) for fair ensemble-size comparison
N_RF_TREES    = 30   # identical forests for MissForest and SWRF-Impute
MAX_DEPTH     = 10
MAX_ITER      = 10   # Gibbs cycles for MICE burn-in; EM iterations for MissForest
N_MICE_CHAINS = 5    # canonical R-mice m=5; n_runs imputations are split across these chains
N_SWRF_CHAINS = 5    # validation-time only: run the §4.3 single-chain algorithm M times, pool outputs

# ---------------------------------------------------------------------------
# Metric helpers

def RMSE_masked(X_original, X_imputed, mask):
  """RMSE on masked cells, computed in standardized space (StandardScaler fit
  on the ground-truth matrix so units are comparable across features)."""
  scaler = StandardScaler().fit(X_original)
  X_og   = scaler.transform(X_original)
  X_imp  = scaler.transform(X_imputed)
  return np.sqrt(np.mean((X_og[mask] - X_imp[mask])**2))

def eig_log_l2(true, imp, eps=1e-8):
  """L2 distance between log eigenvalue spectra - measures variance-structure recovery."""
  return np.sqrt(np.sum((np.log(true + eps) - np.log(imp + eps))**2))

def iqr_coverage(X_true, ensemble, mask):
  """
  Fraction of masked true values inside the cell-wise IQR (25-75th percentile)
  of an ensemble of imputed matrices. Well-calibrated imputers give ~= 0.5.
  Coverage well below 0.5 -> under-dispersed (over-confident);
  coverage well above 0.5 -> over-dispersed (under-confident).
  """
  q25 = np.percentile(ensemble, 25, axis=0)
  q75 = np.percentile(ensemble, 75, axis=0)
  within = (X_true[mask] >= q25[mask]) & (X_true[mask] <= q75[mask])
  return float(np.mean(within))

def procrustes_dist(true_vecs, imp_vecs):
  """Frobenius distance between true and imputed PC loading matrices after
  optimal orthogonal alignment. No scaling - preserves comparability."""
  R, _ = orthogonal_procrustes(true_vecs.T, imp_vecs.T)
  return np.linalg.norm(true_vecs.T - imp_vecs.T @ R, 'fro')

# ---------------------------------------------------------------------------
# Standardization helpers - applied once, commonly, before any imputer runs.

def _standardize(X_masked):
  """Per-feature z-score using NaN-aware mean and std."""
  col_mean = np.nanmean(X_masked, axis=0)
  col_std  = np.nanstd(X_masked, axis=0)
  col_std  = np.where(col_std < 1e-8, 1.0, col_std)
  return col_mean, col_std, (X_masked - col_mean) / col_std

def _unstandardize(X_std, col_mean, col_std):
  """Inverse z-score. Broadcasts over leading axes - works for (N, P) and (K, N, P)."""
  return X_std * col_std + col_mean

def _standardize_bounds(bounds_list, col_mean, col_std):
  """Transform SWRF's per-feature (lo, hi) physical bounds into standardized space."""
  return [(
    (lo - col_mean[i]) / col_std[i] if lo is not None else None,
    (hi - col_mean[i]) / col_std[i] if hi is not None else None,
  ) for i, (lo, hi) in enumerate(bounds_list)]

# ---------------------------------------------------------------------------
# Per-imputer wrappers - every wrapper takes already-standardized input and
# returns standardized output. Unstandardization happens at the common
# call-site in _impute_all().

def _run_mean(X_masked_std):
  return SimpleImputer(strategy='mean').fit_transform(X_masked_std)

def _run_median(X_masked_std):
  return SimpleImputer(strategy='median').fit_transform(X_masked_std)

def _run_knn(X_masked_std):
  return KNNImputer(n_neighbors=5).fit_transform(X_masked_std)

def _run_swrf(X_masked_std, bounds_list_std, rng):
  """Validation-time SWRF: run the single-chain algorithm of §4.3 `N_SWRF_CHAINS`
  times and pool the post-burn-in outputs into one ensemble. The algorithm
  itself is unchanged - each chain is one Markov chain over completed datasets
  with its own initialization, burn-in, and post-burn-in trace. Pooling
  independent chains prevents per-chain mode-trapping, which empirically
  improves both point-estimate RMSE/EigL2 and IQR coverage at the cost of
  ~2x wall time per call. Matches the validation-time use of canonical MICE
  (also 5 chains).

  Per-chain config: n_iters=4, draws_per_iter=3, burn_in=8 -> 4 post-burn-in
  matrices per chain x N_SWRF_CHAINS chains = 20 total imputations, matching
  the ensemble sizes of MICE and kNNxKDE for symmetric IQR estimation."""
  chains = []
  for _ in range(N_SWRF_CHAINS):
    sub_rng = np.random.default_rng(rng.integers(0, 2**31))
    chains.append(SWRF_Impute(X_masked_std, bounds_list_std,
                              n_iters=4, draws_per_iter=3, burn_in=8,
                              n_trees=N_RF_TREES, max_depth=MAX_DEPTH, rng=sub_rng))
  X_out = np.vstack(chains)
  return X_out, np.mean(X_out, axis=0)

def _run_missforest(X_masked_std, rng):
  rf_state = int(rng.integers(0, 2**31))
  rf       = RandomForestRegressor(n_estimators=N_RF_TREES, max_depth=MAX_DEPTH, random_state=rf_state)
  return IterativeImputer(estimator=rf, max_iter=MAX_ITER, random_state=rf_state).fit_transform(X_masked_std)

def _run_mice(X_masked_std, n_runs, rng):
  """Canonical MICE via statsmodels: per-feature OLS + Predictive Mean Matching
  (k_pmm=20 donors by default), as in van Buuren & Groothuis-Oudshoorn (2011).

  `N_MICE_CHAINS` independent chains x per-chain snapshots = `n_runs` imputations.
  Each chain is initialised by mean-fill, burned in for MAX_ITER Gibbs cycles,
  then snapshotted at thinning interval 1 (one further Gibbs cycle between
  snapshots). This matches the canonical R-mice recommendation m=5 (with
  within-chain thinning to reach `n_runs` total imputations for IQR coverage)
  and amortises the burn-in across snapshots rather than paying it `n_runs`
  times.

  statsmodels.mice uses np.random global state for PMM donor selection, so
  each chain seeds it explicitly from the method-stream rng."""
  n_chains    = min(N_MICE_CHAINS, n_runs)
  base_snaps  = n_runs // n_chains
  extra_snaps = n_runs %  n_chains   # spread remainder across the first `extra_snaps` chains
  cols        = [f"f{i}" for i in range(X_masked_std.shape[1])]
  matrices    = []
  for c in range(n_chains):
    n_snaps_c = base_snaps + (1 if c < extra_snaps else 0)
    np.random.seed(int(rng.integers(0, 2**31)))
    md = smm.MICEData(pd.DataFrame(X_masked_std, columns=cols))
    md.update_all(n_iter=MAX_ITER)                                # burn-in
    for _ in range(n_snaps_c):
      md.update_all(n_iter=1)                                     # thin = 1 Gibbs cycle
      matrices.append(md.data.values.copy())
  ensemble = np.stack(matrices, axis=0)
  return ensemble, np.mean(ensemble, axis=0)

def _run_kkde(X_masked_std, n_draws, rng):
  """Lalande & Doya (2023). The canonical defaults `h=0.03` and `tau=1/50` were
  tuned on min-max-[0,1]-normalized data (see utils.normalization in the upstream
  repo). The harness hands us z-scored input; we min-max it before calling kNNxKDE
  so `h` and `tau` operate in the regime they were tuned for, then transform draws
  back to z-score space so the harness's outer unstandardize recovers original units.

  Algebraically, z-score-then-min-max equals min-max on the original raw data:
  the sigma cancels, so this is equivalent to giving kNNxKDE [0,1]-normalized input
  even though it's been through the common standardization first."""
  col_min   = np.nanmin(X_masked_std, axis=0)
  col_max   = np.nanmax(X_masked_std, axis=0)
  col_range = np.where(col_max - col_min < 1e-8, 1.0, col_max - col_min)
  X_minmax  = (X_masked_std - col_min) / col_range

  np.random.seed(int(rng.integers(0, 2**31)))
  kkde_draws = KNNxKDE(h=0.03, tau=1.0/50.0).impute_samples(X_minmax, nb_draws=n_draws)

  # Initialize in [0,1] space: observed cells keep their min-max value; cells in
  # no-donor patterns fall back to the per-column [0,1]-space mean.
  col_mean_mm = np.nanmean(X_minmax, axis=0)
  X_init      = np.where(np.isnan(X_minmax), col_mean_mm[np.newaxis, :], X_minmax)
  ensemble_mm = np.tile(X_init[np.newaxis, :, :], (n_draws, 1, 1))
  for (row, col), cell_draws in kkde_draws.items():
    ensemble_mm[:, row, col] = cell_draws

  # Transform back to z-score space so the harness's _unstandardize recovers
  # the original-units values. Observed cells round-trip exactly:
  # (X_std − min)/range · range + min ≡ X_std.
  ensemble = ensemble_mm * col_range + col_min
  return ensemble, np.mean(ensemble, axis=0)

# ---------------------------------------------------------------------------
# Shared inner-loop body - runs every imputer on a single (j, prop_missing)
# test dataset and returns results in original (unstandardized) units.

def _impute_all(X_masked, bounds_list, rng, n_runs):
  """
  Run all seven imputers on a single test dataset. Standardization is applied
  once at entry; unstandardization once at exit. Returns a dict mapping method
  name -> (point_estimate, ensemble_or_None) in original-data units. The
  ensemble is None for deterministic methods (Mean, Median, KNN, MissForest)
  and an (n_draws, N, P) ndarray for stochastic methods (MICE, SWRF, kNNxKDE).
  """
  col_mean, col_std, X_std = _standardize(X_masked)
  bounds_std               = _standardize_bounds(bounds_list, col_mean, col_std)
  unstd                    = lambda X: _unstandardize(X, col_mean, col_std)

  out = {}

  out["Mean"]        = (unstd(_run_mean(X_std)),   None); print("    Mean Done")
  out["Median"]      = (unstd(_run_median(X_std)), None); print("    Median Done")
  out["KNN"]         = (unstd(_run_knn(X_std)),    None); print("    KNN Done")

  swrf_ens, swrf_pgi = _run_swrf(X_std, bounds_std, rng)
  out["SWRF-Impute"] = (unstd(swrf_pgi), unstd(swrf_ens)); print("    SWRF Done")

  out["MissForest"]  = (unstd(_run_missforest(X_std, rng)), None); print("    MissForest Done")

  mice_ens, X_mice   = _run_mice(X_std, n_runs, rng)
  out["MICE"]        = (unstd(X_mice), unstd(mice_ens)); print("    MICE Done")

  kkde_ens, X_kkde   = _run_kkde(X_std, N_DRAWS_KKDE, rng)
  out["kNNxKDE"]     = (unstd(X_kkde), unstd(kkde_ens)); print("    kNNxKDE Done")

  return out

# ---------------------------------------------------------------------------
# Validation harnesses

def _pair_seed_streams(seed, n_tot, n_props):
  """Two independent streams from a base SeedSequence: one drives mask
  construction (deterministic per (j, prop_idx)), one drives all method
  stochasticity. Decoupling them guarantees the (j, prop_missing) test
  dataset depends only on (seed, j, prop_idx) - not on which methods run
  or in what order."""
  mask_ss, method_ss = np.random.SeedSequence(seed).spawn(2)
  pair_seeds = mask_ss.generate_state(n_tot * n_props).reshape(n_tot, n_props)
  return pair_seeds, np.random.default_rng(method_ss)


def run_validation(mask_fn, mechanism_name, X_known, bounds_list,
                   n_tot=10, props_missing=None, n_runs=35, seed=None):
  """
  Cell-level validation: MCAR, MAR, MNAR. The mask returned by mask_fn has
  shape == X_known.shape, so RMSE and IQR coverage are well-defined on the
  masked cells.

  Saves mean_diff.npy, eigval_dists.npy, coverage.npy, procrustes.npy, and
  props_missing.npy into output/<mechanism_name>_validation_runs/<timestamp>/.

  Parameters
  ----------
  mask_fn         : callable(X_known, prop_missing, rng) -> (X_masked, mask, P_mat)
  mechanism_name  : str   subdirectory tag, e.g. "mcar", "mar", "mnar"
  X_known         : ndarray   complete-case data matrix
  bounds_list     : list of P (lo, hi) tuples - physical bounds per feature
                    for SWRF-Impute; either element may be None (unbounded)
  n_tot           : int   outer repetitions
  props_missing   : array-like  missingness proportions to sweep
  n_runs          : int   draws per missingness level for MICE / SWRF / kNNxKDE
  seed            : int   base random seed

  Returns
  -------
  (mean_diff_dict, eigval_dists_dict, coverage_dict, procrustes_dict,
   props_missing, save_dir)
  """
  if props_missing is None:
    props_missing = np.arange(0.1, 0.7, 0.1)
  props_missing = np.asarray(props_missing)

  pair_seeds, rng = _pair_seed_streams(seed, n_tot, len(props_missing))
  eigvals_true, eigvecs_true = PCA.RunPCA(X_known)

  mean_diff_dict    = {name: [] for name in METHOD_NAMES}
  eigval_dists_dict = {name: [] for name in METHOD_NAMES}
  coverage_dict     = {name: [] for name in STOCHASTIC_METHODS}
  procrustes_dict   = {name: [] for name in METHOD_NAMES}

  for j in range(n_tot):
    print(f"Iteration {j+1}/{n_tot}")
    diff_j   = {name: [] for name in METHOD_NAMES}
    eig_j    = {name: [] for name in METHOD_NAMES}
    cov_j    = {name: [] for name in STOCHASTIC_METHODS}
    proc_j   = {name: [] for name in METHOD_NAMES}

    for k, prop_missing in enumerate(props_missing):
      print(f"  prop_missing={prop_missing:.2f}")

      # Single test dataset for this (j, prop_missing) pair; shared by every method.
      mask_rng       = np.random.default_rng(int(pair_seeds[j, k]))
      X_masked, mask, _ = mask_fn(X_known, prop_missing, mask_rng)

      results = _impute_all(X_masked, bounds_list, rng, n_runs)

      for name, (X_imp, ensemble) in results.items():
        diff_j[name].append(RMSE_masked(X_known, X_imp, mask))
        eig, vecs = PCA.RunPCA(X_imp)
        eig_j[name].append(eig_log_l2(eigvals_true, eig))
        proc_j[name].append(procrustes_dist(eigvecs_true, vecs))
        if name in STOCHASTIC_METHODS:
          cov_j[name].append(iqr_coverage(X_known, ensemble, mask))

    for name in METHOD_NAMES:
      mean_diff_dict[name].append(diff_j[name])
      eigval_dists_dict[name].append(eig_j[name])
      procrustes_dict[name].append(proc_j[name])
    for name in STOCHASTIC_METHODS:
      coverage_dict[name].append(cov_j[name])

  save_dir = _save_run(mechanism_name, props_missing,
                       mean_diff    = mean_diff_dict,
                       eigval_dists = eigval_dists_dict,
                       coverage     = coverage_dict,
                       procrustes   = procrustes_dict)
  return mean_diff_dict, eigval_dists_dict, coverage_dict, procrustes_dict, props_missing, save_dir


def run_validation_rshm(mask_fn, X_known, bounds_list,
                        n_tot=10, props_missing=None, n_runs=35, seed=None):
  """
  Row-deletion validation: RSHM.

  RSHM deletes entire rows (non-detected systems), so X_masked has fewer rows
  than X_known. Per-cell ground truth is undefined for deleted rows, so RMSE
  and IQR coverage are not reported. Only eigenvalue log-L2 and Procrustes
  distance - both measuring how well the imputer recovers the TRUE full-
  population PC spectrum from a biased, row-deleted, cell-masked subset -
  are reported.

  Saves eigval_dists.npy, procrustes.npy, and props_missing.npy into
  output/rshm_validation_runs/<timestamp>/.

  Returns
  -------
  (eigval_dists_dict, procrustes_dict, props_missing, save_dir)
  """
  if props_missing is None:
    props_missing = np.arange(0.1, 0.7, 0.1)
  props_missing = np.asarray(props_missing)

  pair_seeds, rng = _pair_seed_streams(seed, n_tot, len(props_missing))
  eigvals_true, eigvecs_true = PCA.RunPCA(X_known)

  eigval_dists_dict = {name: [] for name in METHOD_NAMES}
  procrustes_dict   = {name: [] for name in METHOD_NAMES}

  for j in range(n_tot):
    print(f"Iteration {j+1}/{n_tot}")
    eig_j  = {name: [] for name in METHOD_NAMES}
    proc_j = {name: [] for name in METHOD_NAMES}

    for k, prop_missing in enumerate(props_missing):
      print(f"  prop_missing={prop_missing:.2f}")

      mask_rng       = np.random.default_rng(int(pair_seeds[j, k]))
      X_masked, _, _ = mask_fn(X_known, prop_missing, mask_rng)

      results = _impute_all(X_masked, bounds_list, rng, n_runs)

      for name, (X_imp, _ensemble) in results.items():
        eig, vecs = PCA.RunPCA(X_imp)
        eig_j[name].append(eig_log_l2(eigvals_true, eig))
        proc_j[name].append(procrustes_dist(eigvecs_true, vecs))

    for name in METHOD_NAMES:
      eigval_dists_dict[name].append(eig_j[name])
      procrustes_dict[name].append(proc_j[name])

  save_dir = _save_run("rshm", props_missing,
                       eigval_dists = eigval_dists_dict,
                       procrustes   = procrustes_dict)
  return eigval_dists_dict, procrustes_dict, props_missing, save_dir


def _save_run(mechanism_name, props_missing, **arrays):
  """Save run artifacts to output/<mechanism_name>_validation_runs/<timestamp>/.
  Each keyword arg becomes a `<name>.npy` file (allow_pickle=True for dicts)."""
  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  save_dir  = os.path.join("output", f"{mechanism_name}_validation_runs", timestamp)
  os.makedirs(save_dir, exist_ok=True)

  for name, obj in arrays.items():
    np.save(os.path.join(save_dir, f"{name}.npy"), obj, allow_pickle=True)
  np.save(os.path.join(save_dir, "props_missing.npy"), props_missing)

  print(f"Saved to {save_dir}")
  return save_dir
