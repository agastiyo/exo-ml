import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

MECHANISMS = ["MCAR", "MAR", "MNAR", "RSHM"]
METRICS = ["rmse", "eig_l2", "iqr_coverage"]
OUT_DIR = "paper_a/results"


def load_scores(run_dir):
    """Flatten a validation run into one row per mechanism, method, missingness level and repeat.

    Args:
        run_dir (str): Folder containing <mechanism>.npz files.

    Returns:
        pd.DataFrame: Columns mechanism, method, p_miss, repeat and one column
            per metric; IQR coverage is NaN for deterministic methods.
    """
    frames = []
    for mechanism in MECHANISMS:
        results = np.load(os.path.join(run_dir, f"{mechanism}.npz"))
        methods, props = results["methods"], results["props_missing"]
        n_repeats = results[METRICS[0]].shape[1]
        m, r, k = np.meshgrid(np.arange(len(methods)), np.arange(n_repeats), np.arange(len(props)), indexing="ij")
        frame = pd.DataFrame({
            "mechanism": mechanism,
            "method": methods[m.ravel()],
            "p_miss": props[k.ravel()],
            "repeat": r.ravel(),
        })
        for metric in METRICS:
            frame[metric] = results[metric].ravel()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(scores):
    """Mean and population standard deviation (ddof = 0, as in the figures) of each metric over repeats.

    Args:
        scores (pd.DataFrame): Output of load_scores.

    Returns:
        pd.DataFrame: One row per mechanism, method and missingness level, with
            <metric>_mean and <metric>_std columns.
    """
    groups = scores.groupby(["mechanism", "method", "p_miss"], sort=False)[METRICS]
    summary = pd.concat([groups.mean().add_suffix("_mean"), groups.std(ddof=0).add_suffix("_std")], axis=1)
    return summary[[f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")]].reset_index()


def main(run_dir, out_dir=OUT_DIR):
    """Write scores.csv, summary.csv and the run's config.json to out_dir.

    Args:
        run_dir (str): Folder containing <mechanism>.npz files and config.json.
        out_dir (str): Tracked results folder.

    Returns:
        list[str]: Paths of the written files.
    """
    os.makedirs(out_dir, exist_ok=True)
    scores = load_scores(run_dir)
    paths = [os.path.join(out_dir, name) for name in ("scores.csv", "summary.csv", "config.json")]
    scores.to_csv(paths[0], index=False, float_format="%.6f")
    summarize(scores).to_csv(paths[1], index=False, float_format="%.6f")
    shutil.copyfile(os.path.join(run_dir, "config.json"), paths[2])
    with open(paths[2]) as f:
        config = json.load(f)
    config["source_run"] = os.path.basename(os.path.normpath(run_dir))
    with open(paths[2], "w") as f:
        json.dump(config, f, indent=2)
    return paths


if __name__ == "__main__":
    for path in main(*sys.argv[1:]):
        print(path)
