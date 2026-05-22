#%%
import numpy as np
import src.utils.datamatrix as DMatrix
from src.validation._common import run_validation, run_validation_rshm
import warnings
import time

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Shared setup — data and bounds are identical across all four mechanisms.
# ──────────────────────────────────────────────────────────────────────────────

synth         = DMatrix.SYNTHETIC_STELLARHOSTS(n_stars=500, seed=42)
X_known       = synth.X()
feature_names = synth.feature_names
bounds_list   = DMatrix.BOUNDS().get_bounds_list(feature_names)
print(f"Synthetic population: {X_known.shape}  features: {feature_names}")

N_TOT  = 30   # outer repetitions per mechanism
N_RUNS = 35   # ensemble draws (MICE, kNNxKDE, SWRF-Impute)
SEED   = 42

# ──────────────────────────────────────────────────────────────────────────────
# Mask functions
# ──────────────────────────────────────────────────────────────────────────────

def MCAR_mask(X_known, prop_missing, rng):
    X_masked  = X_known.copy()
    n_missing = int(np.floor(prop_missing * X_known.size))
    flat_idx  = rng.choice(X_known.size, n_missing, replace=False)
    row_idx, col_idx = np.unravel_index(flat_idx, X_known.shape)
    X_masked[row_idx, col_idx] = np.nan
    return X_masked, np.isnan(X_masked)


def MAR_mask(X_known, prop_missing, rng):
    N, P = X_known.shape
    n_cells_target = int(np.floor(prop_missing * N * P))

    trigger_idx  = rng.integers(0, P)
    trigger      = X_known[:, trigger_idx]
    z_scores     = (trigger - np.nanmean(trigger)) / (np.nanstd(trigger) + 1e-10)
    row_weights  = np.abs(z_scores)
    row_weights /= row_weights.sum()

    eligible_rows, eligible_cols, cell_weights = [], [], []
    for col in range(P):
        if col == trigger_idx:
            continue
        eligible_rows.extend(range(N))
        eligible_cols.extend([col] * N)
        cell_weights.extend(row_weights.tolist())

    eligible_rows  = np.array(eligible_rows)
    eligible_cols  = np.array(eligible_cols)
    cell_weights   = np.array(cell_weights)
    cell_weights  /= cell_weights.sum()

    n_to_mask = min(n_cells_target, len(eligible_rows))
    chosen    = rng.choice(len(eligible_rows), size=n_to_mask, replace=False, p=cell_weights)

    mask = np.zeros((N, P), dtype=bool)
    mask[eligible_rows[chosen], eligible_cols[chosen]] = True

    X_masked = X_known.copy()
    X_masked[mask] = np.nan
    return X_masked, mask


def MNAR_mask(X_known, prop_missing, rng):
    N, P = X_known.shape
    mask  = np.zeros((N, P), dtype=bool)

    z_abs = np.zeros((N, P))
    for j in range(P):
        col      = X_known[:, j]
        z        = (col - np.nanmean(col)) / (np.nanstd(col) + 1e-10)
        z_abs[:, j] = np.abs(z)

    probs = z_abs ** 2
    probs = probs / np.sum(probs)

    n_to_mask   = int(np.floor(prop_missing * N * P))
    flat_indices = rng.choice(N * P, size=n_to_mask, replace=False, p=probs.flatten())
    rows, cols   = np.unravel_index(flat_indices, (N, P))
    mask[rows, cols] = True

    X_masked = X_known.copy()
    X_masked[mask] = np.nan
    return X_masked, mask


def RSHM_mask(X_known, prop_missing, rng,
              alpha_lum=0.30, alpha_teff=0.20,
              beta_transit=0.40, beta_rv=0.35, delta_age=0.30):
    N, P = X_known.shape

    IDX_TEFF = 2; IDX_RAD = 3; IDX_MET = 5; IDX_LUM = 6
    PHOTOMETRIC_COLS   = [IDX_TEFF, IDX_RAD, IDX_LUM, 7]
    SPECTROSCOPIC_COLS = [IDX_TEFF, IDX_MET]
    MASKABLE_COLS      = list(range(2, P))

    def _zscore(col):
        return (col - np.mean(col)) / (np.std(col) + 1e-10)

    P_mat = np.full((N, P), 0.5)
    P_mat[:, 0:2] = 0.0

    z_lum  = _zscore(X_known[:, IDX_LUM])
    z_teff = _zscore(X_known[:, IDX_TEFF])
    row_delta = alpha_lum * (-z_lum) + alpha_teff * (z_teff)
    P_mat[:, MASKABLE_COLS] += row_delta[:, None]

    z_rad = _zscore(X_known[:, IDX_RAD])
    z_met = _zscore(X_known[:, IDX_MET])
    transit_score = z_lum - z_rad
    rv_score      = z_lum + z_met
    P_mat[:, PHOTOMETRIC_COLS]   -= beta_transit * transit_score[:, None]
    P_mat[:, SPECTROSCOPIC_COLS] -= beta_rv      * rv_score[:, None]

    n_total_budget = int(np.floor(prop_missing * N * P))
    n_rows_delete  = int(np.floor(n_total_budget / (2 * P)))
    row_avg        = P_mat[:, MASKABLE_COLS].mean(axis=1)
    delete_idx     = np.argpartition(row_avg, -n_rows_delete)[-n_rows_delete:]

    mask    = np.zeros((N, P), dtype=bool)
    mask    = np.delete(mask,    delete_idx, axis=0)
    P_mat   = np.delete(P_mat,   delete_idx, axis=0)
    X_known = np.delete(X_known, delete_idx, axis=0)
    N      -= n_rows_delete

    n_cells_target = int(np.floor(n_total_budget / 2))
    p_flat  = np.clip(P_mat.flatten(), 0.0, None)
    p_flat /= p_flat.sum()

    flat_indices = rng.choice(int(N * P), size=n_cells_target, replace=False, p=p_flat)
    rows, cols   = np.unravel_index(flat_indices, (N, P))
    mask[rows, cols] = True

    X_masked = X_known.copy()
    X_masked[mask] = np.nan
    return X_masked, mask

# ──────────────────────────────────────────────────────────────────────────────
# Run all four mechanisms
# ──────────────────────────────────────────────────────────────────────────────

mechanisms = [
    ("MCAR", MCAR_mask, "mcar", False),
    ("MAR",  MAR_mask,  "mar",  False),
    ("MNAR", MNAR_mask, "mnar", False),
    ("RSHM", RSHM_mask, "rshm", True),
]

t_total = time.time()

for label, mask_fn, mech_name, is_rshm in mechanisms:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.time()

    if is_rshm:
        run_validation_rshm(mask_fn, X_known, BOUNDS_LIST,
                            n_tot=N_TOT, n_runs=N_RUNS, seed=SEED)
    else:
        run_validation(mask_fn, mech_name, X_known, BOUNDS_LIST,
                       n_tot=N_TOT, n_runs=N_RUNS, seed=SEED)

    elapsed = time.time() - t0
    print(f"  {label} finished in {elapsed/3600:.2f} h")

print(f"\nAll mechanisms complete. Total wall time: {(time.time()-t_total)/3600:.2f} h")

# %%
