import numpy as np
from scipy.special import erf

COUNT_FEATURES = ("sy_pnum", "sy_snum")


def _zscore(X):
    """Z-score a vector, or each column of a matrix.

    Args:
        X (np.ndarray): (N,) vector or (N, P) matrix.

    Returns:
        np.ndarray: Array of the same shape with zero mean and unit std per column.
    """
    return (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-10)


def _two_tail_prob(z):
    """Standard-normal probability P(|Z| <= |z|): 0 at z = 0, approaching 1 in the tails.

    Args:
        z (np.ndarray): Array of z-scores, any shape.

    Returns:
        np.ndarray: Array of the same shape with values in [0, 1).
    """
    return erf(np.abs(z) / np.sqrt(2.0))


def _signed_cdf(z):
    """Standard-normal CDF P(Z <= z): 0.5 at z = 0.

    Args:
        z (np.ndarray): Array of signed z-scores, any shape.

    Returns:
        np.ndarray: Array of the same shape with values in (0, 1).
    """
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def _protect_one_cell_per_row(P_mat, rng):
    """Zero the masking probability of one random cell per row so no row is fully masked.

    Args:
        P_mat (np.ndarray): (N, P) masking weights, modified in place.
        rng (np.random.Generator): Random generator.

    Returns:
        np.ndarray: (N, P) the same array, for chaining.
    """
    N, P = P_mat.shape
    P_mat[np.arange(N), rng.integers(0, P, N)] = 0.0
    return P_mat


def _apply_mask(X, P_mat, n_cells, rng):
    """Sample distinct cells with probability proportional to P_mat and set them to NaN.

    Args:
        X (np.ndarray): (N, P) complete data matrix.
        P_mat (np.ndarray): (N, P) non-negative masking weights; zero cells are never sampled.
        n_cells (int): Number of cells to mask.
        rng (np.random.Generator): Random generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: (N, P) masked copy of X and (N, P) boolean mask.
    """
    p_flat = P_mat.ravel() / P_mat.sum()
    flat_idx = rng.choice(P_mat.size, size=n_cells, replace=False, p=p_flat)
    mask = np.zeros(X.shape, dtype=bool)
    mask.flat[flat_idx] = True
    X_masked = X.copy()
    X_masked[mask] = np.nan
    return X_masked, mask


def mcar_mask(X, prop_missing, rng):
    """Missing completely at random: every cell equally likely, one cell per row kept.

    Args:
        X (np.ndarray): (N, P) complete data matrix.
        prop_missing (float): Fraction of the N * P cells to mask.
        rng (np.random.Generator): Random generator.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (N, P) masked matrix, (N, P)
            boolean mask, and (N,) kept-row indices (all rows).
    """
    P_mat = _protect_one_cell_per_row(np.ones(X.shape), rng)
    n_cells = int(np.floor(prop_missing * X.size))
    X_masked, mask = _apply_mask(X, P_mat, n_cells, rng)
    return X_masked, mask, np.arange(X.shape[0])


def mar_mask(X, prop_missing, rng):
    """Missing at random: masking weight 2Phi(|z|) - 1 of one random, never-masked trigger column.

    The weight is broadcast across all other columns, so rows with extreme
    trigger values lose more cells. At most N * (P - 1) cells are masked.

    Args:
        X (np.ndarray): (N, P) complete data matrix.
        prop_missing (float): Fraction of the N * P cells to mask.
        rng (np.random.Generator): Random generator.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (N, P) masked matrix, (N, P)
            boolean mask, and (N,) kept-row indices (all rows).
    """
    N, P = X.shape
    trigger = rng.integers(0, P)
    P_mat = np.tile(_two_tail_prob(_zscore(X[:, trigger]))[:, None], (1, P))
    P_mat[:, trigger] = 0.0
    n_cells = min(int(np.floor(prop_missing * N * P)), N * (P - 1))
    X_masked, mask = _apply_mask(X, P_mat, n_cells, rng)
    return X_masked, mask, np.arange(N)


def mnar_mask(X, prop_missing, rng):
    """Missing not at random: each cell weighted 2Phi(|z|) - 1 by its own value, one cell per row kept.

    Args:
        X (np.ndarray): (N, P) complete data matrix.
        prop_missing (float): Fraction of the N * P cells to mask.
        rng (np.random.Generator): Random generator.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (N, P) masked matrix, (N, P)
            boolean mask, and (N,) kept-row indices (all rows).
    """
    P_mat = _protect_one_cell_per_row(_two_tail_prob(_zscore(X)), rng)
    n_cells = int(np.floor(prop_missing * X.size))
    X_masked, mask = _apply_mask(X, P_mat, n_cells, rng)
    return X_masked, mask, np.arange(X.shape[0])


def _rshm_probabilities(X, feature_names, baseline):
    """Per-cell RSHM masking probability.

    A signed score L accumulates, on every stellar column: +(-z_lum) for
    Malmquist bias (faint stars), and -(s_transit + s_rv) for detection-method
    favourability, where s_transit = z_lum - z_rad and s_rv = -z_mass.
    Transit-favourable but RV-unfavourable rows also gain +(s_transit + s_rv)
    on [Fe/H]. L is mapped through the standard-normal CDF and averaged with
    the catalog baseline. Count columns get probability zero.

    Args:
        X (np.ndarray): (N, P) complete data matrix.
        feature_names (list[str]): P feature names in column order.
        baseline (np.ndarray): (P,) catalog missing fraction per feature.

    Returns:
        np.ndarray: (N, P) masking probabilities in [0, 1).
    """
    col = {name: i for i, name in enumerate(feature_names)}
    stellar = np.array([name not in COUNT_FEATURES for name in feature_names])

    z_lum  = _zscore(X[:, col["st_lum"]])
    z_rad  = _zscore(X[:, col["st_rad"]])
    z_mass = _zscore(X[:, col["st_mass"]])
    s_transit = z_lum - z_rad
    s_rv      = -z_mass

    L = np.zeros(X.shape)
    L[:, stellar] += (-z_lum - s_transit - s_rv)[:, None]
    asym = (s_transit >= 0) & (s_rv <= 0)
    L[asym, col["st_met_FeH"]] += s_transit[asym] + s_rv[asym]

    P_mat = 0.5 * (_signed_cdf(L) + baseline[None, :])
    P_mat[:, ~stellar] = 0.0
    return P_mat


def rshm_mask(X, prop_missing, rng, *, feature_names, baseline):
    """Realistic Stellar Host Missingness: delete the least detectable rows, then mask cells.

    Half the cell budget removes whole rows with the highest mean stellar-column
    probability (undetected systems); the other half masks cells in the
    surviving rows in proportion to their probability. Count columns are never
    masked.

    Args:
        X (np.ndarray): (N, P) complete data matrix.
        prop_missing (float): Fraction of the N * P cells to remove.
        rng (np.random.Generator): Random generator.
        feature_names (list[str]): P feature names in column order.
        baseline (np.ndarray): (P,) catalog missing fraction per feature.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: (N', P) masked matrix of
            surviving rows, (N', P) boolean mask, and (N',) indices of the
            surviving rows in X.
    """
    N, P = X.shape
    P_mat = _rshm_probabilities(X, feature_names, baseline)
    stellar = np.array([name not in COUNT_FEATURES for name in feature_names])

    n_total = int(np.floor(prop_missing * N * P))
    n_delete = int(np.floor(n_total / (2 * P)))
    row_score = P_mat[:, stellar].mean(axis=1)
    deleted = np.argpartition(row_score, -n_delete)[-n_delete:] if n_delete else np.array([], dtype=int)
    rows = np.setdiff1d(np.arange(N), deleted)

    X_masked, mask = _apply_mask(X[rows], P_mat[rows], n_total // 2, rng)
    return X_masked, mask, rows
