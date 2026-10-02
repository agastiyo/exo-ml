import numpy as np


def pca_eigenvalues(X):
    """Eigenvalues of the correlation matrix (PCA on standardized columns), largest first.

    Args:
        X (np.ndarray): (N, P) complete data matrix.

    Returns:
        np.ndarray: (P,) eigenvalues in descending order.
    """
    std = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(std > 0, std, 1.0)
    C = Z.T @ Z / (Z.shape[0] - 1)
    return np.linalg.eigvalsh(C)[::-1]


def rmse(X_true, ensemble, mask, rows):
    """RMSE of the pooled point estimate (mean over draws) on masked cells.

    Both values are z-scored with the full population's column mean and std so
    every feature, and every mechanism, is on the same scale.

    Args:
        X_true (np.ndarray): (N, P) complete population.
        ensemble (np.ndarray): (K, N', P) imputed matrices for the kept rows.
        mask (np.ndarray): (N', P) boolean mask of imputed cells.
        rows (np.ndarray): (N',) indices of the kept rows in X_true.

    Returns:
        float: Root-mean-square error in standardized units.
    """
    mu, sigma = X_true.mean(axis=0), X_true.std(axis=0)
    truth = (X_true[rows] - mu) / sigma
    estimate = (ensemble.mean(axis=0) - mu) / sigma
    return float(np.sqrt(np.mean((truth[mask] - estimate[mask]) ** 2)))


def eig_log_l2(X_true, ensemble, mask, rows, eps=1e-8):
    """L2 distance between log eigenvalue spectra of the population and the pooled imputations.

    Eigenvalues are computed on each draw and averaged over draws (Rubin
    pooling of the estimand), then compared with the full population's
    spectrum. mask and rows are unused; they keep the metric signature uniform.

    Args:
        X_true (np.ndarray): (N, P) complete population.
        ensemble (np.ndarray): (K, N', P) imputed matrices for the kept rows.
        mask (np.ndarray): (N', P) boolean mask of imputed cells (unused).
        rows (np.ndarray): (N',) indices of the kept rows in X_true (unused).
        eps (float): Floor added before taking logs.

    Returns:
        float: L2 norm of the log-eigenvalue difference.
    """
    true_eig = pca_eigenvalues(X_true)
    pooled_eig = np.mean([pca_eigenvalues(draw) for draw in ensemble], axis=0)
    return float(np.linalg.norm(np.log(true_eig + eps) - np.log(pooled_eig + eps)))


def iqr_coverage(X_true, ensemble, mask, rows):
    """Fraction of masked true values inside the cell-wise 25-75% range of the draws.

    A calibrated sampler gives about 0.5; lower means under-dispersed. Undefined
    (NaN) for a single-draw ensemble.

    Args:
        X_true (np.ndarray): (N, P) complete population.
        ensemble (np.ndarray): (K, N', P) imputed matrices for the kept rows.
        mask (np.ndarray): (N', P) boolean mask of imputed cells.
        rows (np.ndarray): (N',) indices of the kept rows in X_true.

    Returns:
        float: Coverage in [0, 1], or NaN when K == 1.
    """
    if ensemble.shape[0] == 1:
        return float("nan")
    q25, q75 = np.percentile(ensemble, [25, 75], axis=0)
    truth = X_true[rows]
    return float(np.mean((truth[mask] >= q25[mask]) & (truth[mask] <= q75[mask])))


METRICS = {"rmse": rmse, "eig_l2": eig_log_l2, "iqr_coverage": iqr_coverage}
