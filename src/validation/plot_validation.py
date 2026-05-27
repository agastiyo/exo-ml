"""
Plot the four metric panels (RMSE, eigenvalue log-L2, Procrustes, IQR coverage)
for a single timestamped validation-run folder.

Edit `RUN_DIR` to point at the run you want to plot. The plotter handles the
RSHM case (no per-cell RMSE, no IQR coverage) gracefully.
"""
#%%
import os
import numpy as np
import matplotlib.pyplot as plt

# Path to the timestamped run folder to plot.
RUN_DIR = "output/rshm_validation_runs/20260526_130836"

#%%
def _load(path):
    return np.load(path, allow_pickle=True).item() if os.path.exists(path) else None


def _plot_metric(metric_dict, methods, props, ylabel, title, out_path,
                 *, ideal_line=None, ylim=None):
    """One mean±std error-bar curve per method, saved to out_path."""
    plt.figure(figsize=(10, 6))
    for name in methods:
        data  = np.array(metric_dict[name])    # (n_tot, n_props)
        means = data.mean(axis=0)
        stds  = data.std(axis=0)
        plt.errorbar(props, means, yerr=stds, marker='o', label=name)
    if ideal_line is not None:
        plt.axhline(ideal_line, color='k', linestyle='--', linewidth=1, alpha=0.6,
                    label=f'Ideal ({ideal_line})')
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Fraction of Missing Data", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()


#%%
# Load all four metric files (some may be absent — RSHM lacks mean_diff and coverage).
mean_diff_dict    = _load(os.path.join(RUN_DIR, "mean_diff.npy"))
eigval_dists_dict = _load(os.path.join(RUN_DIR, "eigval_dists.npy"))
coverage_dict     = _load(os.path.join(RUN_DIR, "coverage.npy"))
procrustes_dict   = _load(os.path.join(RUN_DIR, "procrustes.npy"))
props_missing     = np.load(os.path.join(RUN_DIR, "props_missing.npy"))

methods            = list((mean_diff_dict or eigval_dists_dict).keys())
stochastic_methods = list(coverage_dict.keys()) if coverage_dict is not None else []

# Derive title prefix from the folder path, e.g. "MCAR" from "mcar_validation_runs".
mechanism_tag = os.path.basename(os.path.dirname(RUN_DIR)).replace("_validation_runs", "").upper()

#%%
if mean_diff_dict is not None:
    _plot_metric(mean_diff_dict, methods, props_missing,
                 ylabel="RMSE (on masked entries)",
                 title=f"{mechanism_tag} Imputation Performance",
                 out_path=os.path.join(RUN_DIR, "performance.png"))
else:
    print(f"{mechanism_tag}: skipping RMSE plot (not defined for this mechanism).")

#%%
if eigval_dists_dict is not None:
    _plot_metric(eigval_dists_dict, methods, props_missing,
                 ylabel="Log L2 dist from true Eigval spectra",
                 title=f"{mechanism_tag} Pattern Destruction",
                 out_path=os.path.join(RUN_DIR, "pattern.png"))

#%%
if coverage_dict is not None:
    _plot_metric(coverage_dict, stochastic_methods, props_missing,
                 ylabel="IQR Coverage of True Values",
                 title=f"{mechanism_tag} Uncertainty Calibration",
                 out_path=os.path.join(RUN_DIR, "coverage.png"),
                 ideal_line=0.5, ylim=(0, 1))
else:
    print(f"{mechanism_tag}: skipping IQR coverage plot (not defined for this mechanism).")

#%%
if procrustes_dict is not None:
    _plot_metric(procrustes_dict, methods, props_missing,
                 ylabel="Procrustes Distance (loading geometry)",
                 title=f"{mechanism_tag} PC Loading Geometry Recovery",
                 out_path=os.path.join(RUN_DIR, "procrustes.png"))
else:
    print(f"{mechanism_tag}: no procrustes.npy found — skipping (old run folder).")

# %%
