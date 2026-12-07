import os
import sys

import matplotlib.pyplot as plt
import numpy as np

MECHANISMS = ["MCAR", "MAR", "MNAR", "RSHM"]
METRICS = [
    ("rmse",         "RMSE on masked cells (standardized)", None),
    ("eig_l2",       "EigL2 (log-$L^2$ eigenvalue distance)", None),
    ("iqr_coverage", "IQR coverage",                         0.5),
]
STYLE = {
    "SWRF-Impute": ("#2a78d6", "o"),
    "MICE":        ("#eb6834", "s"),
    "MissForest":  ("#1baf7a", "^"),
    "kNNxKDE":     ("#eda100", "D"),
    "KNN":         ("#e87ba4", "v"),
    "Mean":        ("#008300", "P"),
    "Median":      ("#4a3aa7", "X"),
}
INK, MUTED, GRID = "#222222", "#666666", "#e4e4e0"


def _style_axis(ax):
    """Apply recessive grid, spines and tick colors to one panel.

    Args:
        ax (matplotlib.axes.Axes): Panel to style.

    Returns:
        None
    """
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)


def _plot_panel(ax, scores, methods, props, ideal):
    """Plot mean +/- std over repeats against missingness, one line per method.

    Methods whose scores are all NaN (coverage for deterministic methods) are
    skipped. Methods are offset slightly in x so error bars do not overlap.

    Args:
        ax (matplotlib.axes.Axes): Panel to draw on.
        scores (np.ndarray): (n_methods, R, K) scores.
        methods (np.ndarray): (n_methods,) method names.
        props (np.ndarray): (K,) missingness levels.
        ideal (float | None): Value drawn as a dashed reference line.

    Returns:
        None
    """
    shown = [m for m, s in zip(methods, scores) if not np.all(np.isnan(s))]
    offsets = np.linspace(-0.012, 0.012, len(shown))
    for name, method_scores in zip(methods, scores):
        if name not in shown:
            continue
        color, marker = STYLE[name]
        x = props + offsets[shown.index(name)]
        ax.errorbar(x, method_scores.mean(axis=0), yerr=method_scores.std(axis=0), color=color,
                    marker=marker, markersize=5, linewidth=2 if name == "SWRF-Impute" else 1.2,
                    elinewidth=0.8, capsize=0, label=name, zorder=3 if name == "SWRF-Impute" else 2)
    if ideal is not None:
        ax.axhline(ideal, color=MUTED, linestyle="--", linewidth=1, zorder=1)
    ax.set_xticks(props)
    _style_axis(ax)


def plot_metric(run_dir, metric, ylabel, ideal, out_path):
    """Draw one metric for all four mechanisms as a 2x2 grid of panels sharing a y-axis.

    Args:
        run_dir (str): Folder containing <mechanism>.npz files.
        metric (str): Metric key in the .npz files.
        ylabel (str): Y-axis label.
        ideal (float | None): Value drawn as a dashed reference line.
        out_path (str): Path of the saved PNG.

    Returns:
        str: out_path.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharey=True, sharex=True)
    for ax, mechanism in zip(axes.ravel(), MECHANISMS):
        results = np.load(os.path.join(run_dir, f"{mechanism}.npz"))
        _plot_panel(ax, results[metric], results["methods"], results["props_missing"], ideal)
        ax.set_title(mechanism, fontsize=11, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("Fraction missing $p_{\\mathrm{miss}}$", fontsize=10, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=10, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_run(run_dir, out_dir=None):
    """Draw one four-panel figure per metric for a validation run.

    Args:
        run_dir (str): Folder containing <mechanism>.npz files.
        out_dir (str | None): Output folder; run_dir if None.

    Returns:
        list[str]: Paths of the saved PNGs.
    """
    out_dir = out_dir or run_dir
    os.makedirs(out_dir, exist_ok=True)
    return [plot_metric(run_dir, metric, ylabel, ideal, os.path.join(out_dir, f"validation_{metric}.png"))
            for metric, ylabel, ideal in METRICS]


if __name__ == "__main__":
    for path in plot_run(*sys.argv[1:]):
        print(path)
