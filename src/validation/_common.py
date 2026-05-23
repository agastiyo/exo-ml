import numpy as np
import os
from datetime import datetime
from scipy.linalg import orthogonal_procrustes
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from src.utils.impute import SWRF_Impute
from src.utils.knnxkde import KNNxKDE
import src.utils.pca as PCA

METHOD_NAMES       = ["Mean", "Median", "KNN", "MICE", "MissForest", "kNNxKDE", "SWRF-Impute"]
STOCHASTIC_METHODS = ["MICE", "SWRF-Impute", "kNNxKDE"]   # true posterior samplers — IQR coverage computed
N_DRAWS_KKDE       = 35                         # kNNxKDE: match MICE n_runs for fair ensemble-size comparison

# RF hyperparameters — shared by MissForest and SWRF-Impute so both use identical forests
N_RF_TREES = 30
MAX_DEPTH  = 10
MAX_ITER   = 10   # EM convergence budget shared by MissForest and MICE

# ---------------------------------------------------------------------------
# Metric helpers

def RMSE_masked(X_original, X_imputed, mask):
  scaler = StandardScaler().fit(X_original)
  X_og   = scaler.transform(X_original)
  X_imp  = scaler.transform(X_imputed)
  return np.sqrt(np.mean((X_og[mask] - X_imp[mask])**2))

def eig_log_l2(true, imp, eps=1e-8):
  return np.sqrt(np.sum((np.log(true + eps) - np.log(imp + eps))**2))

def iqr_coverage(X_true, ensemble, mask):
  """
  Fraction of masked true values that fall inside the cell-wise IQR
  (25th to 75th percentile) of an ensemble of imputed matrices.

  A well-calibrated imputer gives coverage ≈ 0.5. Coverage well below 0.5
  indicates under-dispersed (over-confident) draws; coverage well above
  0.5 indicates over-dispersed (under-confident) draws.

  Parameters
  ----------
  X_true   : (N, P) ndarray    ground-truth complete-case matrix
  ensemble : (K, N, P) ndarray K imputed matrices stacked along axis 0
  mask     : (N, P) bool       True where the cell was held out
  """
  q25 = np.percentile(ensemble, 25, axis=0)
  q75 = np.percentile(ensemble, 75, axis=0)
  within = (X_true[mask] >= q25[mask]) & (X_true[mask] <= q75[mask])
  return float(np.mean(within))

def procrustes_dist(true_vecs, imp_vecs):
  """
  Frobenius distance between true and imputed PC loading matrices after
  optimal orthogonal alignment (no scaling — preserves comparability).

  Parameters
  ----------
  true_vecs : (P, P) ndarray  columns are eigenvectors from complete-case PCA
  imp_vecs  : (P, P) ndarray  columns are eigenvectors from imputed PCA

  Returns
  -------
  float  ||true_vecs.T - imp_vecs.T @ R||_F  after optimal rotation R
  """
  R, _ = orthogonal_procrustes(true_vecs.T, imp_vecs.T)
  return np.linalg.norm(true_vecs.T - imp_vecs.T @ R, 'fro')

# ---------------------------------------------------------------------------
# Standardization helper (used by KNN, MICE, kNNxKDE)

def _standardize(X_masked):
  col_mean = np.nanmean(X_masked, axis=0)
  col_std  = np.nanstd(X_masked, axis=0)
  col_std  = np.where(col_std < 1e-8, 1.0, col_std)
  return col_mean, col_std, (X_masked - col_mean) / col_std

# ---------------------------------------------------------------------------
# Imputation method helpers

def _run_mean(X_masked):
  return SimpleImputer(strategy='mean').fit_transform(X_masked)

def _run_median(X_masked):
  return SimpleImputer(strategy='median').fit_transform(X_masked)

def _run_knn(X_masked):
  col_mean, col_std, X_scaled = _standardize(X_masked)
  return KNNImputer(n_neighbors=5).fit_transform(X_scaled) * col_std + col_mean

def _run_swrf(X_masked, bounds_list, rng):
  swrf_rng = np.random.default_rng(rng.integers(0, 2**31))
  X_out    = SWRF_Impute(X_masked, bounds_list, n_trees=N_RF_TREES, max_depth=MAX_DEPTH, rng=swrf_rng)
  return X_out, np.mean(X_out, axis=0)

def _run_missforest(X_masked, rng):
  rf_state = int(rng.integers(0, 2**31))
  rf       = RandomForestRegressor(n_estimators=N_RF_TREES, max_depth=MAX_DEPTH, random_state=rf_state)
  return IterativeImputer(estimator=rf, max_iter=MAX_ITER, random_state=rf_state).fit_transform(X_masked)

def _run_mice(X_masked, n_runs, rng):
  col_mean, col_std, X_scaled = _standardize(X_masked)
  matrices = []
  for _ in range(n_runs):
    state = int(rng.integers(0, 2**31))
    X_std = IterativeImputer(max_iter=MAX_ITER, random_state=state,
                             sample_posterior=True).fit_transform(X_scaled)
    matrices.append(X_std * col_std + col_mean)
  ensemble = np.stack(matrices, axis=0)
  return ensemble, np.mean(ensemble, axis=0)

def _run_kkde(X_masked, n_draws, rng):
  col_mean, col_std, X_scaled = _standardize(X_masked)
  N_r, P_r   = X_masked.shape
  np.random.seed(int(rng.integers(0, 2**31)))
  kkde_draws = KNNxKDE(h=0.03, tau=1.0/50.0).impute_samples(X_scaled, nb_draws=n_draws)
  # Initialize: observed cells keep actual value; missing cells fall back to column mean.
  # Cells with imputable patterns will be overridden by kNNxKDE draws below.
  X_init   = np.where(np.isnan(X_masked), col_mean[np.newaxis, :], X_masked)  # (N_r, P_r)
  ensemble = np.tile(X_init[np.newaxis, :, :], (n_draws, 1, 1))               # (n_draws, N_r, P_r)
  for (row, col), cell_draws in kkde_draws.items():
    ensemble[:, row, col] = cell_draws * col_std[col] + col_mean[col]
  return ensemble, np.mean(ensemble, axis=0)

# ---------------------------------------------------------------------------
# Validation harnesses

def run_validation(mask_fn, mechanism_name, X_known, bounds_list,
                   n_tot=10, props_missing=None, n_runs=35, seed=None):
  """
  Run the full imputation validation harness for a given missingness mechanism.

  Saves mean_diff.npy, eigval_dists.npy, coverage.npy, procrustes.npy, and
  props_missing.npy into a timestamped subfolder under
  output/<mechanism_name>_validation_runs/.

  Parameters
  ----------
  mask_fn         : callable(X_known, prop_missing, rng) -> (X_masked, mask, P_mat)
  mechanism_name  : str   e.g. "mcar", "mar", "mnar"
  X_known         : ndarray  complete-case data matrix
  bounds_list     : list of P tuples (lo, hi) — physical bounds per feature for
                    SWRF-Impute; either element may be None (unbounded on that side)
  n_tot           : int   number of outer repetitions
  props_missing   : array-like  missingness proportions to sweep
  n_runs          : int   draws per missingness level for MICE, SWRF-Impute, and
                          kNNxKDE (true posterior samplers). MissForest is run
                          once — it is near-deterministic.
  seed            : int   base random seed

  Returns
  -------
  mean_diff_dict, eigval_dists_dict, coverage_dict, procrustes_dict, props_missing, save_dir
  """
  if props_missing is None:
    props_missing = np.arange(0.1, 0.7, 0.1)
  props_missing = np.asarray(props_missing)

  rng = np.random.default_rng(seed)
  eigvals_true, eigvecs_true = PCA.RunPCA(X_known)

  mean_diff_dict    = {name: [] for name in METHOD_NAMES}
  eigval_dists_dict = {name: [] for name in METHOD_NAMES}
  coverage_dict     = {name: [] for name in STOCHASTIC_METHODS}
  procrustes_dict   = {name: [] for name in METHOD_NAMES}

  for j in range(n_tot):
    print(f"Iteration {j+1}/{n_tot}")
    diff_dict    = {name: [] for name in METHOD_NAMES}
    eigvals_dict = {name: [] for name in METHOD_NAMES}
    cov_dict     = {name: [] for name in STOCHASTIC_METHODS}
    proc_dict    = {name: [] for name in METHOD_NAMES}

    for prop_missing in props_missing:
      print(f"  prop_missing={prop_missing:.2f}")

      mask_rng       = np.random.default_rng(rng.integers(0, 2**31))
      X_masked, mask, _ = mask_fn(X_known, prop_missing, mask_rng)

      X_mean   = _run_mean(X_masked);   print("    Mean Done")
      X_median = _run_median(X_masked); print("    Median Done")
      X_knn    = _run_knn(X_masked);    print("    KNN Done")

      for name, X_imp in [("Mean", X_mean), ("Median", X_median), ("KNN", X_knn)]:
        diff_dict[name].append(RMSE_masked(X_known, X_imp, mask))
        eig, vecs = PCA.RunPCA(X_imp)
        eigvals_dict[name].append(eig_log_l2(eigvals_true, eig))
        proc_dict[name].append(procrustes_dist(eigvecs_true, vecs))

      X_out, X_pgi = _run_swrf(X_masked, bounds_list, rng)
      print("    SWRF Done")
      diff_dict["SWRF-Impute"].append(RMSE_masked(X_known, X_pgi, mask))
      eig, vecs = PCA.RunPCA(X_pgi)
      eigvals_dict["SWRF-Impute"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["SWRF-Impute"].append(procrustes_dist(eigvecs_true, vecs))
      cov_dict["SWRF-Impute"].append(iqr_coverage(X_known, X_out, mask))

      X_mf = _run_missforest(X_masked, rng)
      print("    MissForest Done")
      diff_dict["MissForest"].append(RMSE_masked(X_known, X_mf, mask))
      eig, vecs = PCA.RunPCA(X_mf)
      eigvals_dict["MissForest"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MissForest"].append(procrustes_dist(eigvecs_true, vecs))

      mice_ens, X_mice = _run_mice(X_masked, n_runs, rng)
      print("    MICE Done")
      diff_dict["MICE"].append(RMSE_masked(X_known, X_mice, mask))
      eig, vecs = PCA.RunPCA(X_mice)
      eigvals_dict["MICE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MICE"].append(procrustes_dist(eigvecs_true, vecs))
      cov_dict["MICE"].append(iqr_coverage(X_known, mice_ens, mask))

      kkde_ens, X_kkde = _run_kkde(X_masked, N_DRAWS_KKDE, rng)
      print("    kNNxKDE Done")
      diff_dict["kNNxKDE"].append(RMSE_masked(X_known, X_kkde, mask))
      eig, vecs = PCA.RunPCA(X_kkde)
      eigvals_dict["kNNxKDE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["kNNxKDE"].append(procrustes_dist(eigvecs_true, vecs))
      cov_dict["kNNxKDE"].append(iqr_coverage(X_known, kkde_ens, mask))

    for name in METHOD_NAMES:
      mean_diff_dict[name].append(diff_dict[name])
      eigval_dists_dict[name].append(eigvals_dict[name])
      procrustes_dict[name].append(proc_dict[name])
    for name in STOCHASTIC_METHODS:
      coverage_dict[name].append(cov_dict[name])

  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  save_dir  = os.path.join("output", f"{mechanism_name}_validation_runs", timestamp)
  os.makedirs(save_dir, exist_ok=True)

  np.save(os.path.join(save_dir, "mean_diff.npy"),    mean_diff_dict,    allow_pickle=True)
  np.save(os.path.join(save_dir, "eigval_dists.npy"), eigval_dists_dict, allow_pickle=True)
  np.save(os.path.join(save_dir, "coverage.npy"),     coverage_dict,     allow_pickle=True)
  np.save(os.path.join(save_dir, "procrustes.npy"),   procrustes_dict,   allow_pickle=True)
  np.save(os.path.join(save_dir, "props_missing.npy"), props_missing)

  print(f"Saved to {save_dir}")
  return mean_diff_dict, eigval_dists_dict, coverage_dict, procrustes_dict, props_missing, save_dir


def run_validation_rshm(mask_fn, X_known, bounds_list,
                        n_tot=10, props_missing=None, n_runs=35, seed=None):
  """
  RSHM-specific validation harness.

  RSHM deletes entire rows (non-detected systems), so per-cell ground truth
  is unavailable for deleted rows. This harness measures only population-level
  eigenvalue recovery: how well each imputer reconstructs the TRUE full-population
  PC spectrum from a biased, row-deleted, cell-masked subset.

  Parameters
  ----------
  mask_fn         : callable(X_known, prop_missing, rng) -> (X_masked, mask, P_mat)
                    mask_fn is expected to return X_masked with fewer rows than
                    X_known (RSHM deletes rows); the mask and P_mat return values
                    are unused here.
  X_known         : ndarray  complete-case data matrix (full population, N rows)
  bounds_list     : list of P tuples (lo, hi) for SWRF-Impute
  n_tot           : int   number of outer repetitions
  props_missing   : array-like  missingness proportions to sweep
  n_runs          : int   draws for MICE and SWRF-Impute
  seed            : int   base random seed

  Returns
  -------
  eigval_dists_dict, procrustes_dict, props_missing, save_dir
  """
  if props_missing is None:
    props_missing = np.arange(0.1, 0.7, 0.1)
  props_missing = np.asarray(props_missing)

  rng = np.random.default_rng(seed)
  eigvals_true, eigvecs_true = PCA.RunPCA(X_known)

  eigval_dists_dict = {name: [] for name in METHOD_NAMES}
  procrustes_dict   = {name: [] for name in METHOD_NAMES}

  for j in range(n_tot):
    print(f"Iteration {j+1}/{n_tot}")
    eigvals_dict = {name: [] for name in METHOD_NAMES}
    proc_dict    = {name: [] for name in METHOD_NAMES}

    for prop_missing in props_missing:
      print(f"  prop_missing={prop_missing:.2f}")

      mask_rng    = np.random.default_rng(rng.integers(0, 2**31))
      X_masked, _, _ = mask_fn(X_known, prop_missing, mask_rng)

      X_mean   = _run_mean(X_masked);   print("    Mean Done")
      X_median = _run_median(X_masked); print("    Median Done")
      X_knn    = _run_knn(X_masked);    print("    KNN Done")

      for name, X_imp in [("Mean", X_mean), ("Median", X_median), ("KNN", X_knn)]:
        eig, vecs = PCA.RunPCA(X_imp)
        eigvals_dict[name].append(eig_log_l2(eigvals_true, eig))
        proc_dict[name].append(procrustes_dist(eigvecs_true, vecs))

      _, X_pgi = _run_swrf(X_masked, bounds_list, rng)
      print("    SWRF Done")
      eig, vecs = PCA.RunPCA(X_pgi)
      eigvals_dict["SWRF-Impute"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["SWRF-Impute"].append(procrustes_dist(eigvecs_true, vecs))

      X_mf = _run_missforest(X_masked, rng)
      print("    MissForest Done")
      eig, vecs = PCA.RunPCA(X_mf)
      eigvals_dict["MissForest"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MissForest"].append(procrustes_dist(eigvecs_true, vecs))

      _, X_mice = _run_mice(X_masked, n_runs, rng)
      print("    MICE Done")
      eig, vecs = PCA.RunPCA(X_mice)
      eigvals_dict["MICE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MICE"].append(procrustes_dist(eigvecs_true, vecs))

      _, X_kkde = _run_kkde(X_masked, N_DRAWS_KKDE, rng)
      print("    kNNxKDE Done")
      eig, vecs = PCA.RunPCA(X_kkde)
      eigvals_dict["kNNxKDE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["kNNxKDE"].append(procrustes_dist(eigvecs_true, vecs))

    for name in METHOD_NAMES:
      eigval_dists_dict[name].append(eigvals_dict[name])
      procrustes_dict[name].append(proc_dict[name])

  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  save_dir  = os.path.join("output", "rshm_validation_runs", timestamp)
  os.makedirs(save_dir, exist_ok=True)

  np.save(os.path.join(save_dir, "eigval_dists.npy"), eigval_dists_dict, allow_pickle=True)
  np.save(os.path.join(save_dir, "procrustes.npy"),   procrustes_dict,   allow_pickle=True)
  np.save(os.path.join(save_dir, "props_missing.npy"), props_missing)

  print(f"Saved to {save_dir}")
  return eigval_dists_dict, procrustes_dict, props_missing, save_dir
