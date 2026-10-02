import os
import sys

import matplotlib.pyplot as plt
import numpy as np

PANELS = [
    ("rmse",         "RMSE on masked cells (standardized)", "Imputation accuracy",     None),
    ("eig_l2",       "Log-L2 distance to true eigenvalues", "Eigenvalue recovery",     None),
    ("iqr_coverage", "IQR coverage of true values",         "Uncertainty calibration", 0.5),
]


def _plot_metric(scores, methods, props, ylabel, title, out_path, ideal=None):
    """Plot mean +/- std over repeats against missingness, one line per method.

    Methods whose scores are all NaN (e.g. coverage for deterministic methods)
    are skipped.

    Args:
        scores (np.ndarray): (n_methods, R, K) scores.
        methods (np.ndarray): (n_methods,) method names.
        props (np.ndarray): (K,) missingness levels.
        ylabel (str): Y-axis label.
        title (str): Figure title.
        out_path (str): Path of the saved PNG.
        ideal (float | None): Value drawn as a dashed reference line.

    Returns:
        None
    """
    plt.figure(figsize=(10, 6))
    for name, method_scores in zip(methods, scores):
        if np.all(np.isnan(method_scores)):
            continue
        plt.errorbar(props, method_scores.mean(axis=0), yerr=method_scores.std(axis=0),
                     marker="o", label=name)
    if ideal is not None:
        plt.axhline(ideal, color="k", linestyle="--", linewidth=1, alpha=0.6, label=f"Ideal ({ideal})")
        plt.ylim(0, 1)
    plt.xlabel("Fraction of missing data", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_run(run_dir):
    """Plot every metric for every mechanism file in a validation run folder.

    Args:
        run_dir (str): Folder containing <mechanism>.npz files.

    Returns:
        list[str]: Paths of the saved PNGs.
    """
    saved = []
    for file in sorted(f for f in os.listdir(run_dir) if f.endswith(".npz")):
        mechanism = file.removesuffix(".npz")
        results = np.load(os.path.join(run_dir, file))
        for metric, ylabel, title, ideal in PANELS:
            out_path = os.path.join(run_dir, f"{mechanism}_{metric}.png")
            _plot_metric(results[metric], results["methods"], results["props_missing"],
                         ylabel, f"{mechanism} {title}", out_path, ideal)
            saved.append(out_path)
    return saved


if __name__ == "__main__":
    for path in plot_run(sys.argv[1]):
        print(path)
