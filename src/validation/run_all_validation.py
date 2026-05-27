"""
Validation harness entry point.

Builds a complete-case synthetic stellar host population, then runs the full
imputer benchmark under four missingness mechanisms (MCAR, MAR, MNAR, RSHM).

Each mask function returns (X_masked, mask, P_mat), where:
  - P_mat is the per-cell missingness probability matrix in (0, 1) constructed
    from physics-derived standard-normal signals via the error function:
      * MCAR  — uniform P_mat (all cells equally likely)
      * MAR   — P_mat = 2Φ(|z_trigger|) - 1, broadcast across non-trigger cols
      * MNAR  — P_mat = 2Φ(|z|) - 1 per cell (tails more likely missing)
      * RSHM  — signed-z accumulator over physics-derived terms (Malmquist
                bias + detection-method favorability + metallicity asymmetry),
                converted to probability via the one-sided standard-normal CDF
                Φ(L), then averaged with the empirical per-feature missingness
                baseline from real STELLARHOSTS. RSHM additionally deletes
                rows (least-detectable systems) before per-cell sampling.
  - X_masked replaces the sampled cells with NaN. For RSHM, X_masked also has
    fewer rows than X_known.
  - mask is True where a cell was held out (None of the mechanisms touch the
    count features sy_pnum or sy_snum).
"""
#%%
import numpy as np
import time
import warnings
from scipy.special import erf

import src.utils.datamatrix as DMatrix
from src.validation._common import run_validation, run_validation_rshm

_SQRT_2 = np.sqrt(2.0)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Shared setup
# ──────────────────────────────────────────────────────────────────────────────

synth         = DMatrix.SYNTHETIC_STELLARHOSTS(n_stars=500, seed=42)
X_known       = synth.X()
feature_names = synth.feature_names
bounds_list   = DMatrix.BOUNDS().get_bounds_list(feature_names)
print(f"Synthetic population: {X_known.shape}  features: {feature_names}")

# Empirical per-feature missingness rates from the real STELLARHOSTS catalog.
# Used as the RSHM baseline so synthetic masks match the real catalog's
# column-marginal missingness by construction. RSHM is validation-only and
# never applied to real STELLARHOSTS, so this is a deliberate design choice.
_REAL_RATES = DMatrix.STELLARHOSTS().get_missingness()
_BASELINE   = np.array([_REAL_RATES.get(f, 0.0) for f in feature_names])
assert _BASELINE[0] == 0.0 and _BASELINE[1] == 0.0, \
    "sy_pnum and sy_snum must be 0% missing in STELLARHOSTS by definition"

# Feature indices for the synthetic_stellarhosts column order:
# [sy_pnum, sy_snum, st_teff, st_rad, st_mass, st_met_FeH, st_lum, st_logg, st_age]
# RSHM physics signals only need these four indices; teff and logg are not
# explicit signals (they enter the data through the synthetic-physics relations).
_IDX_RAD  = feature_names.index('st_rad')
_IDX_MASS = feature_names.index('st_mass')
_IDX_MET  = feature_names.index('st_met_FeH')
_IDX_LUM  = feature_names.index('st_lum')

N_TOT  = 30   # outer repetitions per mechanism (Lalande & Doya 2023: 20; Stekhoven 2012: 50)
N_RUNS = 20   # ensemble draws for MICE / kNNxKDE; SWRF defaults yield 20 post-burn-in matrices
SEED   = 10025734

# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def _zscore(X):
    """Z-score. 1D: standard z-score. 2D: column-wise."""
    if X.ndim == 1:
        return (X - np.mean(X)) / (np.std(X) + 1e-10)
    return (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-10)


def _two_tail_prob(z):
    """P(|Z| ≤ |z|) under the standard normal — integral of φ from -|z| to +|z|.
    Returns a per-cell weight in [0, 1) that's 0 at z=0 and approaches 1 in the tails."""
    return erf(np.abs(z) / _SQRT_2)


def _signed_cdf(z):
    """P(Z ≤ z) under the standard normal — one-sided CDF for signed z.
    Returns a value in (0, 1): 0.5 at z=0, > 0.5 for z > 0, < 0.5 for z < 0."""
    return 0.5 * (1.0 + erf(z / _SQRT_2))


def _sample_cells(P_mat, n_cells, rng):
    """
    Sample n_cells distinct cell indices proportional to P_mat (any positive
    scale; normalized internally). Returns (row_idx, col_idx) arrays.
    Cells with P_mat == 0 are never selected.
    """
    p_flat = P_mat.flatten()
    p_flat = p_flat / p_flat.sum()
    flat_indices = rng.choice(P_mat.size, size=n_cells, replace=False, p=p_flat)
    return np.unravel_index(flat_indices, P_mat.shape)


def _apply_mask(X_known, P_mat, n_cells, rng):
    """Sample n_cells from P_mat, NaN them in a copy of X_known. Returns (X_masked, mask)."""
    row_idx, col_idx = _sample_cells(P_mat, n_cells, rng)
    mask = np.zeros(X_known.shape, dtype=bool)
    mask[row_idx, col_idx] = True
    X_masked = X_known.copy()
    X_masked[mask] = np.nan
    return X_masked, mask


# ──────────────────────────────────────────────────────────────────────────────
# Mask functions — each returns (X_masked, mask, P_mat) with P_mat in (0, 1)
# ──────────────────────────────────────────────────────────────────────────────

def MCAR_mask(X_known, prop_missing, rng):
    """Uniform P_mat — sum-to-1 normalization at sample time gives true MCAR."""
    P_mat = np.ones(X_known.shape)

    # zero out the missingness prob one random cell per row to ensure no row is completely empty
    n_rows, n_cols = P_mat.shape
    for i in range(n_rows):
        j = rng.integers(0, n_cols)
        P_mat[i, j] = 0.0

    n = int(np.floor(prop_missing * X_known.size))
    X_masked, mask = _apply_mask(X_known, P_mat, n, rng)
    return X_masked, mask, P_mat


def MAR_mask(X_known, prop_missing, rng):
    """Per-cell weight = 2Φ(|z_trigger|) - 1, broadcast across non-trigger cols."""
    N, P        = X_known.shape
    trigger_idx = rng.integers(0, P)
    weight      = _two_tail_prob(_zscore(X_known[:, trigger_idx]))    # shape (N,)
    P_mat       = np.tile(weight[:, None], (1, P))
    P_mat[:, trigger_idx] = 0.0                                        # trigger untouchable

    n = min(int(np.floor(prop_missing * N * P)), N * (P - 1))
    X_masked, mask = _apply_mask(X_known, P_mat, n, rng)
    return X_masked, mask, P_mat


def MNAR_mask(X_known, prop_missing, rng):
    """Per-cell weight = 2Φ(|z|) - 1 — extreme values in either direction more likely missing."""
    P_mat = _two_tail_prob(_zscore(X_known))
    
    # zero out the missingness prob one random cell per row to ensure no row is completely empty
    n_rows, n_cols = P_mat.shape
    for i in range(n_rows):
        j = rng.integers(0, n_cols)
        P_mat[i, j] = 0.0

    n = int(np.floor(prop_missing * X_known.size))
    X_masked, mask = _apply_mask(X_known, P_mat, n, rng)
    return X_masked, mask, P_mat


def _compute_rshm_pmat(X_known):
    """
    Hyperparameter-free RSHM. Builds a signed accumulated-z matrix from
    physics-derived terms (Steps 1, 2, metallicity asymmetry), converts each
    cell's signed z to a probability via Φ (one-sided standard-normal CDF),
    then averages with the empirical per-feature baseline missingness from
    real STELLARHOSTS.

    Step 1 — Malmquist bias: whole-row INCREASE in z for faint stars.
    Step 2 — Detection method: whole-row DECREASE in z for stars favorable to
             transit (z_lum - z_rad) or RV (-z_mass) detection, plus a
             metallicity-only INCREASE for transit-favorable but RV-unfavorable
             rows (photometric data exists, spectroscopic does not).

    sy_pnum / sy_snum are hard-zeroed (never masked by definition).
    """
    N, P = X_known.shape

    # 1. Start the signed-z accumulator at zero.
    L = np.zeros((N, P))

    z_lum  = _zscore(X_known[:, _IDX_LUM])
    z_rad  = _zscore(X_known[:, _IDX_RAD])
    z_mass = _zscore(X_known[:, _IDX_MASS])
    s_transit = z_lum - z_rad
    s_rv      = -z_mass

    # 2. Apply all calculations (signed; positive = more missing).
    L[:, 2:] += (-z_lum)[:, None]                  # Step 1: Malmquist (faint → +L)
    L[:, 2:] -= (s_transit + s_rv)[:, None]        # Step 2: detection-favorable → −L
    asym_mask = (s_transit >= 0) & (s_rv <= 0)
    L[asym_mask, _IDX_MET] += (s_transit[asym_mask] + s_rv[asym_mask])

    # 3. Convert signed z → probability via standard-normal CDF.
    P_z = _signed_cdf(L)                           # in (0, 1); 0.5 at L=0

    # 4. Mean with per-feature empirical baseline.
    P_b   = np.tile(_BASELINE, (N, 1))
    P_mat = 0.5 * (P_z + P_b)

    # 5. Definitional invariant.
    P_mat[:, 0:2] = 0.0                            # sy_pnum, sy_snum untouchable
    return P_mat


def RSHM_mask(X_known, prop_missing, rng):
    """
    Realistic Stellar Host Missingness. Returns the pre-row-deletion P_mat
    (shape N*P) along with the post-deletion (X_masked, mask) of shape
    (N_survivors)*P.

    Step 1: delete the rows with highest row-mean P_mat (least detectable),
            consuming half the budget.
    Step 2: sample individual cells from the survivors' P_mat (other half).
    """
    N, P  = X_known.shape
    P_mat = _compute_rshm_pmat(X_known)

    # Step 1 — row deletion (half the budget)
    n_total       = int(np.floor(prop_missing * N * P))
    n_rows_delete = int(np.floor(n_total / (2 * P)))
    row_avg       = P_mat[:, 2:].mean(axis=1)
    delete_idx    = np.argpartition(row_avg, -n_rows_delete)[-n_rows_delete:]
    keep_idx      = np.setdiff1d(np.arange(N), delete_idx)

    X_survivors = X_known[keep_idx]
    P_survivors = P_mat[keep_idx]

    # Step 2 — cell masking (other half). sy_pnum/sy_snum are 0 in P_survivors,
    # so they contribute zero probability and never get sampled.
    n_cells = int(np.floor(n_total / 2))
    X_masked, mask = _apply_mask(X_survivors, P_survivors, n_cells, rng)
    return X_masked, mask, P_mat


# ──────────────────────────────────────────────────────────────────────────────
# Mechanisms registry
# ──────────────────────────────────────────────────────────────────────────────

MECHANISMS = [
    ("MCAR", "mcar", MCAR_mask),
    ("MAR",  "mar",  MAR_mask),
    ("MNAR", "mnar", MNAR_mask),
    ("RSHM", "rshm", RSHM_mask),
]


# ──────────────────────────────────────────────────────────────────────────────
# P_mat diagnostics
# ──────────────────────────────────────────────────────────────────────────────

def _print_pmat_diagnostics(prop_missing=0.5, seed=SEED):
    """
    Print three diagnostic tables for the P_mat of each mechanism:
      (1) whole-matrix summary stats
      (2) per-feature summary stats (per mechanism)
      (3) cross-feature covariance matrix (per mechanism)
    """
    pmats = {label: fn(X_known, prop_missing, np.random.default_rng(seed))[2]
             for label, _, fn in MECHANISMS}

    print(f"\n{'='*78}")
    print(f"  P_mat diagnostics  (prop_missing={prop_missing:.2f}, seed={seed})")
    print(f"{'='*78}")

    # ---- (1) whole-matrix summary ----
    print("\nWhole-matrix summary:")
    print(f"  {'mechanism':<10}  {'min':>8}  {'max':>8}  {'mean':>8}  {'std':>8}")
    for label, P in pmats.items():
        print(f"  {label:<10}  {P.min():8.4f}  {P.max():8.4f}  "
              f"{P.mean():8.4f}  {P.std():8.4f}")

    # ---- (2) per-feature stats ----
    for label, P in pmats.items():
        print(f"\n{label} per-feature:")
        print(f"  {'feature':<14}  {'min':>8}  {'max':>8}  {'mean':>8}  {'std':>8}")
        for j, f in enumerate(feature_names):
            col = P[:, j]
            print(f"  {f:<14}  {col.min():8.4f}  {col.max():8.4f}  "
                  f"{col.mean():8.4f}  {col.std():8.4f}")

    # ---- (3) cross-feature covariance ----
    for label, P in pmats.items():
        print(f"\n{label} feature covariance matrix:")
        cov   = np.cov(P.T)
        short = [f[:8] for f in feature_names]
        print(f"  {'':<11}" + "".join(f"{s:>10}" for s in short))
        for i, f in enumerate(feature_names):
            row = "".join(f"{cov[i, j]:+10.4f}" for j in range(len(feature_names)))
            print(f"  {f[:10]:<11}{row}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _print_pmat_diagnostics()

    t_total = time.time()
    for label, mech_name, mask_fn in MECHANISMS:
        print(f"\n{'='*60}\n  {label}\n{'='*60}")
        t0 = time.time()
        if mech_name == "rshm":
            run_validation_rshm(mask_fn, X_known, bounds_list,
                                n_tot=N_TOT, n_runs=N_RUNS, seed=SEED)
        else:
            run_validation(mask_fn, mech_name, X_known, bounds_list,
                           n_tot=N_TOT, n_runs=N_RUNS, seed=SEED)
        print(f"  {label} finished in {(time.time()-t0)/3600:.2f} h")

    print(f"\nAll mechanisms complete. Total wall time: {(time.time()-t_total)/3600:.2f} h")

# %%
