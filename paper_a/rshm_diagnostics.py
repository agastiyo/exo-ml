import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_a import run_validation as rv
from src.data import catalog_missing_rates, get_bounds, make_synthetic_population
from paper_a.imputers import METHODS, impute_all
from paper_a.metrics import eig_log_l2, pca_eigenvalues
from paper_a.plot_validation import INK, MUTED, STYLE, _style_axis

RESULTS_DIR      = "paper_a/results"
FIGURE_PATH      = "paper_a/figures/rshm_flattening.png"
EXAMPLE_PROP     = 0.3
DIAGNOSTIC_SEED  = 20261004


def _setup():
    """Build the population, bounds and the RSHM mask function used by every diagnostic.

    Returns:
        tuple[np.ndarray, list[tuple], callable]: (N, P) population, P bounds,
            and the RSHM mask function (X, prop, rng) -> (X_masked, mask, rows).
    """
    X, names = make_synthetic_population(rv.N_STARS, rv.POP_SEED)
    mask_fn = rv.build_mechanisms(names, catalog_missing_rates(names))["RSHM"]
    return X, get_bounds(names), mask_fn


def _log_spectrum(ensemble):
    """Log of the draw-averaged eigenvalue spectrum.

    Args:
        ensemble (np.ndarray): (K, N, P) completed matrices.

    Returns:
        np.ndarray: (P,) log eigenvalues, largest first.
    """
    return np.log(np.mean([pca_eigenvalues(draw) for draw in ensemble], axis=0))


def flattening(out_dir=RESULTS_DIR):
    """Decompose RSHM EigL2 into a row-deletion shift and an imputation shift, one pass per fraction.

    For each fraction, g = log spectrum(surviving true rows) - log spectrum(population)
    is the deletion shift and s = log spectrum(imputed) - log spectrum(surviving
    true rows) the imputation shift, per eigenvalue. The correction c = s . (-g) / |g|
    is how far imputation moves the spectrum back toward the population: c = |g|
    exactly offsets the deletion shift along its direction, and c > |g| overshoots.

    Args:
        out_dir (str): Folder for rshm_flattening.csv.

    Returns:
        pd.DataFrame: One row per fraction, method and eigenvalue index with
            deletion_shift, imputation_shift, correction, deletion_norm and eig_l2.
    """
    X, bounds, mask_fn = _setup()
    rng = np.random.default_rng(DIAGNOSTIC_SEED)
    log_pop = np.log(pca_eigenvalues(X))
    rows = []
    for prop in rv.PROPS_MISSING:
        X_masked, mask, kept = mask_fn(X, prop, rng)
        ensembles = impute_all(X_masked, bounds, rng)
        gap = np.log(pca_eigenvalues(X[kept])) - log_pop
        for method in METHODS:
            shift = _log_spectrum(ensembles[method]) - np.log(pca_eigenvalues(X[kept]))
            correction = shift @ -gap / np.linalg.norm(gap)
            eig_l2 = eig_log_l2(X, ensembles[method], mask, kept)
            for j in range(len(gap)):
                rows.append({"p_miss": prop, "method": method, "component": j + 1,
                             "deletion_shift": gap[j], "imputation_shift": shift[j],
                             "correction": correction, "deletion_norm": np.linalg.norm(gap),
                             "eig_l2": eig_l2})
        print(f"flattening p={prop:.1f} done")
    table = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "rshm_flattening.csv"), index=False, float_format="%.6f")
    return table


def plot(results_dir=RESULTS_DIR, out_path=FIGURE_PATH):
    """Two-panel figure: correction against fraction, and per-eigenvalue shifts at one fraction.

    Args:
        results_dir (str): Folder holding rshm_flattening.csv.
        out_path (str): Path of the saved PNG.

    Returns:
        str: out_path.
    """
    table = pd.read_csv(os.path.join(results_dir, "rshm_flattening.csv"))
    per_prop = table[table["component"] == 1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    for method in METHODS:
        color, marker = STYLE[method]
        sub = per_prop[per_prop["method"] == method]
        left.plot(sub["p_miss"], sub["correction"], color=color, marker=marker, markersize=5,
                  linewidth=2 if method == "SWRF-Impute" else 1.2, label=method)
    gap = per_prop.groupby("p_miss")["deletion_norm"].first()
    left.plot(gap.index, gap.values, color=INK, linestyle="--", linewidth=1.2, label="Deletion shift $|g|$")
    left.axhline(0, color=MUTED, linewidth=0.8)
    left.set_xticks(rv.PROPS_MISSING)
    left.set_xlabel("Fraction missing $p_{\\mathrm{miss}}$", fontsize=10, color=INK)
    left.set_ylabel("Correction toward population $c$", fontsize=10, color=INK)
    left.set_title("(a) Imputation shift along the deletion direction", fontsize=10, color=INK)
    _style_axis(left)

    example = table[np.isclose(table["p_miss"], EXAMPLE_PROP)]
    components = np.sort(example["component"].unique())
    shown = ["Mean", "MissForest", "MICE", "SWRF-Impute"]
    width = 0.8 / (len(shown) + 1)
    deletion = example[example["method"] == shown[0]].sort_values("component")["deletion_shift"]
    right.bar(components - 0.4 + width / 2, deletion, width, color="#9a9a94", label="Deletion shift $g$")
    for i, method in enumerate(shown, start=1):
        sub = example[example["method"] == method].sort_values("component")
        right.bar(components - 0.4 + width * (i + 0.5), sub["imputation_shift"], width,
                  color=STYLE[method][0], label=method)
    right.axhline(0, color=MUTED, linewidth=0.8)
    right.set_xticks(components)
    right.set_xticklabels([f"PC{j}" for j in components])
    right.set_ylabel("Shift in log eigenvalue", fontsize=10, color=INK)
    right.set_title(f"(b) Per-eigenvalue shifts at $p_{{\\mathrm{{miss}}}} = {EXAMPLE_PROP}$", fontsize=10, color=INK)
    _style_axis(right)

    left.legend(frameon=False, fontsize=8)
    right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main(step="all"):
    """Run the RSHM eigenvalue diagnostics.

    Args:
        step (str): "flattening", "plot" or "all".

    Returns:
        None
    """
    warnings.filterwarnings("ignore")
    if step in ("flattening", "all"):
        flattening()
    if step in ("plot", "all"):
        print(plot())


if __name__ == "__main__":
    main(*sys.argv[1:])
