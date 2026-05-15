#%%
import numpy as np
import os
import matplotlib.pyplot as plt

# Path to the timestamped run folder to plot.
run_dir = "output/rshm_validation_runs/20260515_055130"

#%%
def _load(path):
    return np.load(path, allow_pickle=True).item() if os.path.exists(path) else None

mean_diff_dict    = _load(os.path.join(run_dir, "mean_diff.npy"))
eigval_dists_dict = _load(os.path.join(run_dir, "eigval_dists.npy"))
coverage_dict     = _load(os.path.join(run_dir, "coverage.npy"))
props_missing     = np.load(os.path.join(run_dir, "props_missing.npy"))

# Derive method lists from whichever dicts are available
method_names            = list((mean_diff_dict or eigval_dists_dict).keys())
stochastic_method_names = list(coverage_dict.keys()) if coverage_dict is not None else []

# Derive a title prefix from the folder path, e.g. "MCAR" from "mcar_validation_runs"
folder_name   = os.path.basename(os.path.dirname(run_dir))   # "mcar_validation_runs"
mechanism_tag = folder_name.replace("_validation_runs", "").upper()

#%%
# --- RMSE performance plot ---
# Not available for RSHM (row deletion means no per-cell ground truth).

if mean_diff_dict is not None:
  plt.figure(figsize=(10, 6))
  for name in method_names:
    data  = np.array(mean_diff_dict[name])   # shape: (n_tot, n_props)
    means = np.mean(data, axis=0)
    stds  = np.std(data, axis=0)
    plt.errorbar(props_missing, means, yerr=stds, marker='o', label=name)
  plt.xlabel("Fraction of Missing Data", fontsize=12)
  plt.ylabel("RMSE (on masked entries)", fontsize=12)
  plt.title(f"{mechanism_tag} Imputation Performance", fontsize=14)
  plt.grid(alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(run_dir, "performance.png"))
  plt.show()
else:
  print(f"{mechanism_tag}: skipping RMSE plot (not available for this mechanism).")

#%%
# --- Eigenvalue spectrum log-L2 plot ---

if eigval_dists_dict is not None:
  plt.figure(figsize=(10, 6))
  for name in method_names:
    data  = np.array(eigval_dists_dict[name])
    means = np.mean(data, axis=0)
    stds  = np.std(data, axis=0)
    plt.errorbar(props_missing, means, yerr=stds, marker='o', label=name)
  plt.xlabel("Fraction of Missing Data", fontsize=12)
  plt.ylabel("Log L2 dist from true Eigval spectra", fontsize=12)
  plt.title(f"{mechanism_tag} Pattern Destruction", fontsize=14)
  plt.grid(alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(run_dir, "pattern.png"))
  plt.show()

#%%
# --- IQR coverage plot (stochastic methods only) ---
# Ideal calibration: the true masked values fall inside the 25-75 percentile
# range of the ensemble 50% of the time, so a horizontal line at 0.5 is drawn
# for reference. Lower = over-confident, higher = under-confident.
# Not available for RSHM.

if coverage_dict is not None:
  plt.figure(figsize=(10, 6))
  for name in stochastic_method_names:
    data  = np.array(coverage_dict[name])
    means = np.mean(data, axis=0)
    stds  = np.std(data, axis=0)
    plt.errorbar(props_missing, means, yerr=stds, marker='o', label=name)
  plt.axhline(0.5, color='k', linestyle='--', linewidth=1, alpha=0.6, label='Ideal (0.5)')
  plt.xlabel("Fraction of Missing Data", fontsize=12)
  plt.ylabel("IQR Coverage of True Values", fontsize=12)
  plt.title(f"{mechanism_tag} Uncertainty Calibration", fontsize=14)
  plt.ylim(0, 1)
  plt.grid(alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(run_dir, "coverage.png"))
  plt.show()
else:
  print(f"{mechanism_tag}: skipping IQR coverage plot (not available for this mechanism).")

# %%
# --- Procrustes distance plot ---

try:
  procrustes_dict = np.load(os.path.join(run_dir, "procrustes.npy"), allow_pickle=True).item()
  plt.figure(figsize=(10, 6))
  for name in method_names:
    data  = np.array(procrustes_dict[name])
    means = np.mean(data, axis=0)
    stds  = np.std(data, axis=0)
    plt.errorbar(props_missing, means, yerr=stds, marker='o', label=name)
  plt.xlabel("Fraction of Missing Data", fontsize=12)
  plt.ylabel("Procrustes Distance (loading geometry)", fontsize=12)
  plt.title(f"{mechanism_tag} PC Loading Geometry Recovery", fontsize=14)
  plt.grid(alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.savefig(os.path.join(run_dir, "procrustes.png"))
  plt.show()
except FileNotFoundError:
  print("No procrustes.npy found — skipping (old run folder).")

# %%
