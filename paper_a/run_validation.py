import json
import os
import time
import warnings
from datetime import datetime
from functools import partial

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from paper_a import imputers
from src.data import catalog_missing_rates, get_bounds, make_synthetic_population
from paper_a.imputers import METHODS, impute_all
from paper_a.masks import mar_mask, mcar_mask, mnar_mask, rshm_mask
from paper_a.metrics import METRICS

N_STARS       = 500
POP_SEED      = 42
N_REPEATS     = 30
PROPS_MISSING = np.round(np.arange(0.1, 0.7, 0.1), 2)
SEED          = 10025734
OUTPUT_ROOT   = "paper_a/output/validation"


def build_mechanisms(feature_names, baseline):
    """Map each missingness mechanism to a mask function with signature (X, prop, rng).

    Args:
        feature_names (list[str]): P feature names in column order.
        baseline (np.ndarray): (P,) catalog missing fraction per feature, for RSHM.

    Returns:
        dict[str, callable]: Mechanism name to mask function.
    """
    return {
        "MCAR": mcar_mask,
        "MAR":  mar_mask,
        "MNAR": mnar_mask,
        "RSHM": partial(rshm_mask, feature_names=feature_names, baseline=baseline),
    }


def make_seed_streams(seed, n_repeats, n_props):
    """Split a base seed into independent mask seeds and one method generator.

    Each (repeat, prop) mask depends only on (seed, repeat, prop), so every
    method sees the same masked matrix regardless of what the methods draw.

    Args:
        seed (int): Base seed.
        n_repeats (int): Number of repeats R.
        n_props (int): Number of missingness levels K.

    Returns:
        tuple[np.ndarray, np.random.Generator]: (R, K) mask seeds and the
            method generator.
    """
    mask_ss, method_ss = np.random.SeedSequence(seed).spawn(2)
    mask_seeds = mask_ss.generate_state(n_repeats * n_props).reshape(n_repeats, n_props)
    return mask_seeds, np.random.default_rng(method_ss)


def run_mechanism(mask_fn, X_true, bounds, props, n_repeats, seed):
    """Score every method on every metric over all repeats and missingness levels.

    Args:
        mask_fn (callable): Mask function (X, prop, rng) -> (X_masked, mask, rows).
        X_true (np.ndarray): (N, P) complete population.
        bounds (list[tuple]): P (lo, hi) physical bounds.
        props (np.ndarray): (K,) missingness levels.
        n_repeats (int): Number of repeats R.
        seed (int): Base seed.

    Returns:
        dict[str, np.ndarray]: Metric name to (n_methods, R, K) scores.
    """
    mask_seeds, method_rng = make_seed_streams(seed, n_repeats, len(props))
    scores = {metric: np.full((len(METHODS), n_repeats, len(props)), np.nan) for metric in METRICS}

    for r in range(n_repeats):
        for k, prop in enumerate(props):
            print(f"  repeat {r + 1}/{n_repeats}  prop {prop:.2f}")
            X_masked, mask, rows = mask_fn(X_true, prop, np.random.default_rng(mask_seeds[r, k]))
            ensembles = impute_all(X_masked, bounds, method_rng)
            for m, name in enumerate(METHODS):
                for metric, fn in METRICS.items():
                    scores[metric][m, r, k] = fn(X_true, ensembles[name], mask, rows)
    return scores


def save_results(run_dir, mechanism, scores, props):
    """Write one mechanism's scores to <run_dir>/<mechanism>.npz.

    Args:
        run_dir (str): Output directory for this run.
        mechanism (str): Mechanism name, used as the file name.
        scores (dict[str, np.ndarray]): Metric name to (n_methods, R, K) scores.
        props (np.ndarray): (K,) missingness levels.

    Returns:
        str: Path of the written file.
    """
    path = os.path.join(run_dir, f"{mechanism}.npz")
    np.savez(path, methods=np.array(METHODS), props_missing=props, **scores)
    return path


def save_config(run_dir):
    """Write the run and imputer settings to <run_dir>/config.json.

    Args:
        run_dir (str): Output directory for this run.

    Returns:
        str: Path of the written file.
    """
    config = {
        "n_stars": N_STARS, "pop_seed": POP_SEED, "n_repeats": N_REPEATS,
        "props_missing": PROPS_MISSING.tolist(), "seed": SEED,
        "methods": METHODS, "metrics": list(METRICS),
        "n_draws": imputers.N_DRAWS, "n_knn": imputers.N_KNN,
        "n_rf_trees": imputers.N_RF_TREES, "max_depth": imputers.MAX_DEPTH,
        "max_iter": imputers.MAX_ITER, "n_mice_chains": imputers.N_MICE_CHAINS,
        "kkde_h": imputers.KKDE_H, "kkde_tau": imputers.KKDE_TAU,
        "swrf_chains": imputers.SWRF_CHAINS, "swrf_iters": imputers.SWRF_ITERS,
        "swrf_draws_per_iter": imputers.SWRF_DRAWS_PER_ITER, "swrf_burn_in": imputers.SWRF_BURN_IN,
    }
    path = os.path.join(run_dir, "config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    return path


def main():
    """Run the full Paper A validation and save one .npz per mechanism.

    Returns:
        str: The run's output directory.
    """
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

    X_true, feature_names = make_synthetic_population(N_STARS, POP_SEED)
    bounds = get_bounds(feature_names)
    mechanisms = build_mechanisms(feature_names, catalog_missing_rates(feature_names))

    run_dir = os.path.join(OUTPUT_ROOT, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    save_config(run_dir)

    for mechanism, mask_fn in mechanisms.items():
        print(f"{mechanism}")
        start = time.time()
        scores = run_mechanism(mask_fn, X_true, bounds, PROPS_MISSING, N_REPEATS, SEED)
        print(f"{mechanism} saved to {save_results(run_dir, mechanism, scores, PROPS_MISSING)} "
              f"in {(time.time() - start) / 3600:.2f} h")
    return run_dir


if __name__ == "__main__":
    main()
