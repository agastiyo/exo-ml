import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from statsmodels.imputation import mice as smm

from paper_a.knnxkde import KNNxKDE
from src.swrf import SWRF_Impute

METHODS = ["Mean", "Median", "KNN", "MissForest", "MICE", "kNNxKDE", "SWRF-Impute"]

N_DRAWS       = 20
N_KNN         = 5
N_RF_TREES    = 30
MAX_DEPTH     = 10
MAX_ITER      = 10
N_MICE_CHAINS = 5
KKDE_H        = 0.03
KKDE_TAU      = 1.0 / 50.0

SWRF_CHAINS         = 5
SWRF_ITERS          = 4
SWRF_DRAWS_PER_ITER = 3
SWRF_BURN_IN        = 8

assert SWRF_CHAINS * (SWRF_ITERS * SWRF_DRAWS_PER_ITER - SWRF_BURN_IN) == N_DRAWS


def _standardization_stats(X):
    """NaN-aware column mean and std over observed cells; a zero std is replaced by 1.

    Args:
        X (np.ndarray): (N, P) data matrix with NaNs at missing cells.

    Returns:
        tuple[np.ndarray, np.ndarray]: (P,) column means and (P,) column stds.
    """
    col_std = np.nanstd(X, axis=0)
    return np.nanmean(X, axis=0), np.where(col_std < 1e-8, 1.0, col_std)


def _standardize_bounds(bounds, col_mean, col_std):
    """Map physical bounds into standardized units; None stays None.

    Args:
        bounds (list[tuple]): P (lo, hi) bounds in original units.
        col_mean (np.ndarray): (P,) column means.
        col_std (np.ndarray): (P,) column stds, all positive.

    Returns:
        list[tuple]: P (lo, hi) bounds in standardized units.
    """
    return [((lo - col_mean[p]) / col_std[p] if lo is not None else None,
             (hi - col_mean[p]) / col_std[p] if hi is not None else None)
            for p, (lo, hi) in enumerate(bounds)]


def _seed(rng):
    """Draw a 31-bit integer seed for libraries that need one.

    Args:
        rng (np.random.Generator): Random generator.

    Returns:
        int: Seed in [0, 2**31).
    """
    return int(rng.integers(0, 2**31))


def impute_mean(X):
    """Fill each missing cell with its column mean.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.

    Returns:
        np.ndarray: (1, N, P) standardized completed matrix.
    """
    return SimpleImputer(strategy="mean").fit_transform(X)[None]


def impute_median(X):
    """Fill each missing cell with its column median.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.

    Returns:
        np.ndarray: (1, N, P) standardized completed matrix.
    """
    return SimpleImputer(strategy="median").fit_transform(X)[None]


def impute_knn(X):
    """Fill each missing cell with the mean of its N_KNN nearest rows.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.

    Returns:
        np.ndarray: (1, N, P) standardized completed matrix.
    """
    return KNNImputer(n_neighbors=N_KNN).fit_transform(X)[None]


def impute_missforest(X, rng):
    """MissForest: iterative random-forest regression, using the same forests as SWRF-Impute.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.
        rng (np.random.Generator): Random generator.

    Returns:
        np.ndarray: (1, N, P) standardized completed matrix.
    """
    seed = _seed(rng)
    forest = RandomForestRegressor(n_estimators=N_RF_TREES, max_depth=MAX_DEPTH, random_state=seed)
    return IterativeImputer(estimator=forest, max_iter=MAX_ITER, random_state=seed).fit_transform(X)[None]


def impute_mice(X, rng):
    """Canonical MICE (statsmodels OLS + predictive mean matching; van Buuren 2011).

    N_MICE_CHAINS chains are mean-initialized and burned in for MAX_ITER Gibbs
    cycles, then snapshotted once per further cycle until N_DRAWS matrices are
    collected in total. statsmodels draws donors from NumPy's global state, so
    it is seeded per chain.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.
        rng (np.random.Generator): Random generator.

    Returns:
        np.ndarray: (N_DRAWS, N, P) standardized completed matrices.
    """
    columns = [f"f{p}" for p in range(X.shape[1])]
    draws = []
    for chain in range(N_MICE_CHAINS):
        n_snapshots = N_DRAWS // N_MICE_CHAINS + (chain < N_DRAWS % N_MICE_CHAINS)
        np.random.seed(_seed(rng))
        data = smm.MICEData(pd.DataFrame(X, columns=columns))
        data.update_all(n_iter=MAX_ITER)
        for _ in range(n_snapshots):
            data.update_all(n_iter=1)
            draws.append(data.data.values.copy())
    return np.stack(draws)


def impute_knnxkde(X, rng):
    """kNNxKDE (Lalande & Doya 2023) with its published defaults h = 0.03, tau = 1/50.

    Those defaults were tuned on min-max [0, 1] data, so the input is min-max
    scaled first and the draws are mapped back. Cells in missingness patterns
    with no donor rows keep the column mean.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.
        rng (np.random.Generator): Random generator.

    Returns:
        np.ndarray: (N_DRAWS, N, P) standardized completed matrices.
    """
    col_min = np.nanmin(X, axis=0)
    col_range = np.nanmax(X, axis=0) - col_min
    col_range = np.where(col_range < 1e-8, 1.0, col_range)
    X_unit = (X - col_min) / col_range

    np.random.seed(_seed(rng))
    cell_draws = KNNxKDE(h=KKDE_H, tau=KKDE_TAU).impute_samples(X_unit, nb_draws=N_DRAWS)

    filled = np.where(np.isnan(X_unit), np.nanmean(X_unit, axis=0), X_unit)
    ensemble = np.repeat(filled[None], N_DRAWS, axis=0)
    for (row, col), draws in cell_draws.items():
        ensemble[:, row, col] = draws
    return ensemble * col_range + col_min


def impute_swrf(X, bounds, rng):
    """SWRF-Impute pooled over SWRF_CHAINS independent chains.

    Each chain runs SWRF_ITERS iterations of SWRF_DRAWS_PER_ITER draws and
    discards the first SWRF_BURN_IN, so the pooled ensemble holds N_DRAWS
    matrices. Independent chains avoid single-chain mode trapping.

    Args:
        X (np.ndarray): (N, P) standardized matrix with NaNs.
        bounds (list[tuple]): P (lo, hi) bounds in standardized units.
        rng (np.random.Generator): Random generator.

    Returns:
        np.ndarray: (N_DRAWS, N, P) standardized completed matrices.
    """
    chains = [SWRF_Impute(X, bounds, n_iters=SWRF_ITERS, draws_per_iter=SWRF_DRAWS_PER_ITER,
                          burn_in=SWRF_BURN_IN, n_trees=N_RF_TREES, max_depth=MAX_DEPTH,
                          rng=np.random.default_rng(_seed(rng)))
              for _ in range(SWRF_CHAINS)]
    return np.concatenate(chains)


def impute_all(X_masked, bounds, rng):
    """Run every method on one masked matrix.

    The matrix is standardized once with observed-cell statistics, each method
    imputes in standardized units (SWRF with standardized bounds), and every
    ensemble is mapped back to original units. Observed cells round-trip exactly.

    Args:
        X_masked (np.ndarray): (N, P) matrix with NaNs, in original units.
        bounds (list[tuple]): P (lo, hi) physical bounds in original units.
        rng (np.random.Generator): Random generator shared by the stochastic methods.

    Returns:
        dict[str, np.ndarray]: Method name to (K, N, P) ensemble in original
            units; K = 1 for deterministic methods and N_DRAWS otherwise.
    """
    col_mean, col_std = _standardization_stats(X_masked)
    X = (X_masked - col_mean) / col_std
    bounds_std = _standardize_bounds(bounds, col_mean, col_std)

    ensembles = {
        "Mean":        impute_mean(X),
        "Median":      impute_median(X),
        "KNN":         impute_knn(X),
        "MissForest":  impute_missforest(X, rng),
        "MICE":        impute_mice(X, rng),
        "kNNxKDE":     impute_knnxkde(X, rng),
        "SWRF-Impute": impute_swrf(X, bounds_std, rng),
    }
    return {name: ensembles[name] * col_std + col_mean for name in METHODS}
