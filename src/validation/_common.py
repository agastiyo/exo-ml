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

def RMSE_masked(X_original, X_imputed, mask):
  scaler = StandardScaler().fit(X_original)
  X_og = scaler.transform(X_original)
  X_imp = scaler.transform(X_imputed)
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

def run_validation(mask_fn, mechanism_name, X_known, bounds_list,
                   n_tot=10, props_missing=None, n_runs=35, seed=None):
  """
  Run the full imputation validation harness for a given missingness mechanism.

  Saves mean_diff.npy, eigval_dists.npy, and props_missing.npy into a
  timestamped subfolder under output/<mechanism_name>_validation_runs/.

  Parameters
  ----------
  mask_fn         : callable(X_known, prop_missing, rng) -> (X_masked, mask)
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
  mean_diff_dict, eigval_dists_dict, coverage_dict, props_missing, save_dir
  """
  if props_missing is None:
    props_missing = np.arange(0.1, 0.7, 0.1)
  props_missing = np.asarray(props_missing)
  
  rng = np.random.default_rng()
  if seed is not None:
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

      # mask_rng is a child of the master rng, used only by mask_fn.
      # All method seeds are drawn directly from rng, keeping the stream
      # deterministic and independent of mask-function internals.
      mask_rng = np.random.default_rng(rng.integers(0, 2**31))
      X_masked, mask = mask_fn(X_known, prop_missing, mask_rng)

      # ------------------------------------------------------------------
      # Deterministic methods — run once

      X_mean   = SimpleImputer(strategy='mean').fit_transform(X_masked)
      print(f"    Mean Done")
      X_median = SimpleImputer(strategy='median').fit_transform(X_masked)
      print(f"    Median Done")

      col_mean = np.nanmean(X_masked, axis=0)
      col_std  = np.nanstd(X_masked, axis=0)
      col_std  = np.where(col_std < 1e-8, 1.0, col_std)
      X_scaled = (X_masked - col_mean) / col_std
      X_knn    = KNNImputer(n_neighbors=5).fit_transform(X_scaled) * col_std + col_mean
      print(f"    KNN Done")

      for name, X_imp in [("Mean", X_mean), ("Median", X_median), ("KNN", X_knn)]:
        diff_dict[name].append(RMSE_masked(X_known, X_imp, mask))
        eig, vecs = PCA.RunPCA(X_imp)
        eigvals_dict[name].append(eig_log_l2(eigvals_true, eig))
        proc_dict[name].append(procrustes_dist(eigvecs_true, vecs))

      # ------------------------------------------------------------------
      # SWRF-Impute — single Gibbs chain; draws are averaged into a pooled matrix.
      # A child rng is derived from the master so the chain is fully reproducible.

      swrf_rng = np.random.default_rng(rng.integers(0, 2**31))
      X_out    = SWRF_Impute(X_masked, bounds_list, n_trees=N_RF_TREES, max_depth=MAX_DEPTH, rng=swrf_rng)
      X_pgi    = np.mean(X_out, axis=0)
      print(f"    SWRF Done")

      diff_dict["SWRF-Impute"].append(RMSE_masked(X_known, X_pgi, mask))
      eig, vecs = PCA.RunPCA(X_pgi)
      eigvals_dict["SWRF-Impute"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["SWRF-Impute"].append(procrustes_dist(eigvecs_true, vecs))
      cov_dict["SWRF-Impute"].append(iqr_coverage(X_known, X_out, mask))

      # ------------------------------------------------------------------
      # MissForest — near-deterministic; run once.

      rf_state = int(rng.integers(0, 2**31))
      rf  = RandomForestRegressor(n_estimators=N_RF_TREES, max_depth=MAX_DEPTH, random_state=rf_state)
      X_mf = IterativeImputer(estimator=rf, max_iter=MAX_ITER,
                              random_state=rf_state).fit_transform(X_masked)
      print(f"    MissForest Done")

      diff_dict["MissForest"].append(RMSE_masked(X_known, X_mf, mask))
      eig, vecs = PCA.RunPCA(X_mf)
      eigvals_dict["MissForest"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MissForest"].append(procrustes_dist(eigvecs_true, vecs))

      # ------------------------------------------------------------------
      # MICE — true posterior sampler. Run n_runs times; pool cell-wise for
      # RMSE and eigval; full ensemble for IQR coverage.

      mice_matrices = []
      for k in range(n_runs):
        mice_state = int(rng.integers(0, 2**31))
        X_mice = IterativeImputer(max_iter=MAX_ITER, random_state=mice_state,
                                  sample_posterior=True).fit_transform(X_masked)
        mice_matrices.append(X_mice)
        print(f"    MICE {k+1}/{n_runs}")

      mice_ensemble = np.stack(mice_matrices, axis=0)
      X_mice_pooled = np.mean(mice_ensemble, axis=0)
      diff_dict["MICE"].append(RMSE_masked(X_known, X_mice_pooled, mask))
      eig, vecs = PCA.RunPCA(X_mice_pooled)
      eigvals_dict["MICE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MICE"].append(procrustes_dist(eigvecs_true, vecs))
      cov_dict["MICE"].append(iqr_coverage(X_known, mice_ensemble, mask))

      # ------------------------------------------------------------------
      # kNNxKDE — single call returns a sparse dict {(row, col): draws[K]}.
      # Convert to (K, N, P) ensemble: observed cells broadcast from X_masked,
      # missing cells filled from the draw arrays.
      # The upstream implementation uses the legacy np.random global API, so we
      # seed it explicitly here to keep results reproducible across methods.

      N_r, P_r = X_masked.shape
      np.random.seed(int(rng.integers(0, 2**31)))
      kkde_draws = KNNxKDE(h=0.03, tau=1.0/50.0).impute_samples(X_masked, nb_draws=N_DRAWS_KKDE)
      kkde_ensemble = np.where(
          np.isnan(X_masked)[np.newaxis, :, :],
          np.zeros((N_DRAWS_KKDE, N_r, P_r)),
          X_masked[np.newaxis, :, :]
      )
      if kkde_draws is not None:
        for (row, col), cell_draws in kkde_draws.items():
          kkde_ensemble[:, row, col] = cell_draws
      X_kkde_pooled = np.mean(kkde_ensemble, axis=0)
      print(f"    kNNxKDE Done")

      diff_dict["kNNxKDE"].append(RMSE_masked(X_known, X_kkde_pooled, mask))
      eig, vecs = PCA.RunPCA(X_kkde_pooled)
      eigvals_dict["kNNxKDE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["kNNxKDE"].append(procrustes_dist(eigvecs_true, vecs))
      cov_dict["kNNxKDE"].append(iqr_coverage(X_known, kkde_ensemble, mask))

    for name in METHOD_NAMES:
      mean_diff_dict[name].append(diff_dict[name])
      eigval_dists_dict[name].append(eigvals_dict[name])
      procrustes_dict[name].append(proc_dict[name])
    for name in STOCHASTIC_METHODS:
      coverage_dict[name].append(cov_dict[name])

  # ------------------------------------------------------------------
  # Bundle outputs into a timestamped folder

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
  mask_fn         : callable(X_known, prop_missing, rng) -> (X_masked, mask)
                    mask_fn is expected to return X_masked with fewer rows than
                    X_known (RSHM deletes rows); the mask return value is unused.
  X_known         : ndarray  complete-case data matrix (full population, N rows)
  bounds_list     : list of P tuples (lo, hi) for SWRF-Impute
  n_tot           : int   number of outer repetitions
  props_missing   : array-like  missingness proportions to sweep
  n_runs          : int   draws for MICE and SWRF-Impute
  seed            : int   base random seed

  Returns
  -------
  eigval_dists_dict, props_missing, save_dir
  """
  if props_missing is None:
    props_missing = np.arange(0.1, 0.7, 0.1)
  props_missing = np.asarray(props_missing)

  rng = np.random.default_rng()
  if seed is not None:
    rng = np.random.default_rng(seed)

  # True full-population eigenvalues and loading matrix — the targets to recover.
  eigvals_true, eigvecs_true = PCA.RunPCA(X_known)

  eigval_dists_dict = {name: [] for name in METHOD_NAMES}
  procrustes_dict   = {name: [] for name in METHOD_NAMES}

  for j in range(n_tot):
    print(f"Iteration {j+1}/{n_tot}")
    eigvals_dict = {name: [] for name in METHOD_NAMES}
    proc_dict    = {name: [] for name in METHOD_NAMES}

    for prop_missing in props_missing:
      print(f"  prop_missing={prop_missing:.2f}")

      mask_rng = np.random.default_rng(rng.integers(0, 2**31))
      # X_masked has shape (N_surviving, P) — row deletion already applied.
      # mask is unused (no cell-level ground truth for deleted rows).
      X_masked, _ = mask_fn(X_known, prop_missing, mask_rng)

      # ------------------------------------------------------------------
      # Deterministic methods

      X_mean   = SimpleImputer(strategy='mean').fit_transform(X_masked)
      print(f"    Mean Done")
      X_median = SimpleImputer(strategy='median').fit_transform(X_masked)
      print(f"    Median Done")

      col_mean = np.nanmean(X_masked, axis=0)
      col_std  = np.nanstd(X_masked, axis=0)
      col_std  = np.where(col_std < 1e-8, 1.0, col_std)
      X_scaled = (X_masked - col_mean) / col_std
      X_knn    = KNNImputer(n_neighbors=5).fit_transform(X_scaled) * col_std + col_mean
      print(f"    KNN Done")

      for name, X_imp in [("Mean", X_mean), ("Median", X_median), ("KNN", X_knn)]:
        eig, vecs = PCA.RunPCA(X_imp)
        eigvals_dict[name].append(eig_log_l2(eigvals_true, eig))
        proc_dict[name].append(procrustes_dist(eigvecs_true, vecs))

      # ------------------------------------------------------------------
      # SWRF-Impute

      swrf_rng = np.random.default_rng(rng.integers(0, 2**31))
      X_out    = SWRF_Impute(X_masked, bounds_list, n_trees=N_RF_TREES, max_depth=MAX_DEPTH, rng=swrf_rng)
      X_pgi    = np.mean(X_out, axis=0)
      print(f"    SWRF Done")
      eig, vecs = PCA.RunPCA(X_pgi)
      eigvals_dict["SWRF-Impute"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["SWRF-Impute"].append(procrustes_dist(eigvecs_true, vecs))

      # ------------------------------------------------------------------
      # MissForest — near-deterministic; run once.

      rf_state = int(rng.integers(0, 2**31))
      rf  = RandomForestRegressor(n_estimators=N_RF_TREES, max_depth=MAX_DEPTH, random_state=rf_state)
      X_mf = IterativeImputer(estimator=rf, max_iter=MAX_ITER,
                              random_state=rf_state).fit_transform(X_masked)
      print(f"    MissForest Done")
      eig, vecs = PCA.RunPCA(X_mf)
      eigvals_dict["MissForest"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MissForest"].append(procrustes_dist(eigvecs_true, vecs))

      # ------------------------------------------------------------------
      # MICE

      mice_matrices = []
      for k in range(n_runs):
        mice_state = int(rng.integers(0, 2**31))
        X_mice = IterativeImputer(max_iter=MAX_ITER, random_state=mice_state,
                                  sample_posterior=True).fit_transform(X_masked)
        mice_matrices.append(X_mice)
        print(f"    MICE {k+1}/{n_runs}")
      X_mice_pooled = np.mean(np.stack(mice_matrices, axis=0), axis=0)
      eig, vecs = PCA.RunPCA(X_mice_pooled)
      eigvals_dict["MICE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["MICE"].append(procrustes_dist(eigvecs_true, vecs))

      # ------------------------------------------------------------------
      # kNNxKDE

      N_r, P_r = X_masked.shape
      np.random.seed(int(rng.integers(0, 2**31)))
      kkde_draws = KNNxKDE(h=0.03, tau=1.0/50.0).impute_samples(X_masked, nb_draws=N_DRAWS_KKDE)
      kkde_ensemble = np.where(
          np.isnan(X_masked)[np.newaxis, :, :],
          np.zeros((N_DRAWS_KKDE, N_r, P_r)),
          X_masked[np.newaxis, :, :]
      )
      if kkde_draws is not None:
        for (row, col), cell_draws in kkde_draws.items():
          kkde_ensemble[:, row, col] = cell_draws
      X_kkde_pooled = np.mean(kkde_ensemble, axis=0)
      print(f"    kNNxKDE Done")
      eig, vecs = PCA.RunPCA(X_kkde_pooled)
      eigvals_dict["kNNxKDE"].append(eig_log_l2(eigvals_true, eig))
      proc_dict["kNNxKDE"].append(procrustes_dist(eigvecs_true, vecs))

    for name in METHOD_NAMES:
      eigval_dists_dict[name].append(eigvals_dict[name])
      procrustes_dict[name].append(proc_dict[name])

  # ------------------------------------------------------------------
  # Bundle outputs — eigval_dists only (no RMSE, no coverage for RSHM)

  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  save_dir  = os.path.join("output", "rshm_validation_runs", timestamp)
  os.makedirs(save_dir, exist_ok=True)

  np.save(os.path.join(save_dir, "eigval_dists.npy"), eigval_dists_dict, allow_pickle=True)
  np.save(os.path.join(save_dir, "procrustes.npy"),   procrustes_dict,   allow_pickle=True)
  np.save(os.path.join(save_dir, "props_missing.npy"), props_missing)

  print(f"Saved to {save_dir}")
  return eigval_dists_dict, procrustes_dict, props_missing, save_dir
