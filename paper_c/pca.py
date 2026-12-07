"""
From-scratch PCA via standardized covariance, plus Rubin-style pooling for
multi-imputation ensembles.

Exports:
  RunPCA          — single-matrix PCA (standardized → covariance → eigh)
  RubinPool       — pool eigvals/eigvecs/explained-variance across M imputations
  printPCs        — print one PCA's components
  printPooledPCs  — print pooled PCA with mean ± std
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


def RunPCA(X):
  """Standardized-covariance PCA. Returns (eigvals, eigvecs) sorted descending;
  eigvecs columns are principal components."""
  X_standard      = StandardScaler().fit_transform(X)
  C               = (X_standard.T @ X_standard) / (X_standard.shape[0] - 1)
  eigvals, eigvecs = np.linalg.eigh(C)
  order           = np.argsort(eigvals)[::-1]
  return eigvals[order], eigvecs[:, order]


def RubinPool(eigvals_list, eigvecs_list):
  """
  Rubin-pool PCA outputs across M imputations.

  Each imputation is a single completed data matrix; PCA on it is deterministic
  given the data, so the within-imputation variance is zero and the total
  pooled variance reduces to (1 + 1/M)·B where B is the between-imputation
  sample variance (Rubin 1987). Eigenvectors are sign-aligned to the first
  imputation before averaging, since PCs are defined only up to sign.

  Parameters
  ----------
  eigvals_list : (M, P) ndarray or list of M (P,) arrays
      Eigenvalues from RunPCA on each imputation (descending order).
  eigvecs_list : (M, P, P) ndarray or list of M (P, P) arrays
      Eigenvectors from RunPCA on each imputation; columns are PCs.

  Returns
  -------
  eigvals_mean   : (P,)    pooled eigenvalues
  eigvals_std    : (P,)    Rubin-corrected std on eigenvalues
  eigvecs_mean   : (P, P)  sign-aligned mean eigenvectors (columns are PCs)
  eigvecs_std    : (P, P)  Rubin-corrected std on each loading
  explained_mean : (P,)    pooled explained-variance ratio (eigval / Σeigval per imputation)
  explained_std  : (P,)    Rubin-corrected std on the ratio
  """
  eigvals = np.asarray(eigvals_list)                  # (M, P)
  eigvecs = np.asarray(eigvecs_list)                  # (M, P, P)
  M, P    = eigvals.shape
  rubin   = np.sqrt(1.0 + 1.0 / M)                    # (1+1/M) total-variance correction

  # Per-imputation explained-variance ratios.
  explained = eigvals / eigvals.sum(axis=1, keepdims=True)

  # Sign-align each imputation's eigenvectors to the first imputation.
  aligned = eigvecs.copy()
  ref     = aligned[0]
  for i in range(1, M):
    for k in range(P):
      if np.dot(aligned[i, :, k], ref[:, k]) < 0:
        aligned[i, :, k] *= -1

  return (
    eigvals.mean(axis=0),
    eigvals.std(axis=0, ddof=1) * rubin,
    aligned.mean(axis=0),
    aligned.std(axis=0, ddof=1) * rubin,
    explained.mean(axis=0),
    explained.std(axis=0, ddof=1) * rubin,
  )


def printPCs(eigvals, eigvecs, feature_names=None):
  """Print PCA components from a single matrix (point-estimate form)."""
  if not feature_names:
    feature_names = list(range(len(eigvecs[0])))
  assert len(eigvecs[0]) == len(feature_names)

  tot_variance = float(np.sum(eigvals))
  for i, eigval in enumerate(eigvals):
    proportion = eigval / tot_variance
    print(f"Principal Component {i + 1}:")
    print(f"  Eigenvalue: {eigval:.4f}")
    print(f"  Proportion of Variance: {proportion:.4%}")
    print("  Contribution of Features:")
    for feature, contribution in zip(feature_names, eigvecs[:, i]):
      print(f"{feature:>20}: {contribution:>7.4f}")


def printPooledPCs(eigvals_mean, eigvals_std,
                   eigvecs_mean, eigvecs_std,
                   explained_mean, explained_std,
                   feature_names=None):
  """Print Rubin-pooled PCA: per-PC eigenvalue, explained-variance ratio, and
  feature loadings, each as `mean ± std`."""
  P = len(eigvals_mean)
  if not feature_names:
    feature_names = list(range(P))
  assert len(feature_names) == P

  for k in range(P):
    print(f"\nPrincipal Component {k + 1}")
    print("-" * 40)
    print(f"Eigenvalue:               {eigvals_mean[k]:.4f} ± {eigvals_std[k]:.4f}")
    print(f"Explained variance ratio: {explained_mean[k]:.4%} ± {explained_std[k]:.4%}")
    print("\nLoadings (mean ± std):")
    for j, feature in enumerate(feature_names):
      print(f"{feature:>20}: {eigvecs_mean[j, k]:>8.4f} ± {eigvecs_std[j, k]:>7.4f}")
