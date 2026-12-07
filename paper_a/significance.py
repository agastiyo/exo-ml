import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

MECHANISMS = ["MCAR", "MAR", "MNAR", "RSHM"]
METRICS = {
    "rmse":         ("RMSE",         lambda x: x),
    "eig_l2":       ("EigL2",        lambda x: x),
    "iqr_coverage": ("IQR coverage", lambda x: np.abs(x - 0.5)),
}
SHORT_NAMES = {"SWRF-Impute": "SWRF", "kNNxKDE": r"kNN$\times$KDE"}
ALPHA = 0.05
RESULTS_DIR = "paper_a/results"
TABLE_DIR = "paper_a/tables"


def holm(p_values):
    """Holm-Bonferroni adjusted p-values.

    Args:
        p_values (np.ndarray): (n,) raw p-values.

    Returns:
        np.ndarray: (n,) adjusted p-values, capped at 1.
    """
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate((n - np.arange(n)) * p_values[order])
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def test_cell(loss, methods):
    """Compare the best method with the runner-up in one mechanism-fraction cell.

    Args:
        loss (np.ndarray): (n_methods, R) per-realization loss, lower is better;
            all-NaN rows (undefined metric) are ignored.
        methods (np.ndarray): (n_methods,) method names.

    Returns:
        dict: winner, runner_up, their mean losses, the paired t statistic and the raw p-value.
    """
    valid = [m for m in range(len(methods)) if not np.all(np.isnan(loss[m]))]
    ranked = sorted(valid, key=lambda m: loss[m].mean())
    best, second = ranked[0], ranked[1]
    t, p = ttest_rel(loss[best], loss[second])
    return {"winner": methods[best], "runner_up": methods[second],
            "winner_loss": loss[best].mean(), "runner_up_loss": loss[second].mean(), "t": t, "p": p}


def run_tests(scores):
    """Winner-versus-runner-up tests for every metric, mechanism and fraction, Holm-corrected per metric.

    Args:
        scores (pd.DataFrame): paper_a/results/scores.csv as a DataFrame.

    Returns:
        pd.DataFrame: One row per metric, mechanism and fraction with the test
            outcome, the Holm-adjusted p-value and a significance flag.
    """
    rows = []
    for metric, (_, loss_fn) in METRICS.items():
        block = []
        for mechanism in MECHANISMS:
            sub = scores[scores["mechanism"] == mechanism]
            for p_miss in sorted(sub["p_miss"].unique()):
                cell = sub[sub["p_miss"] == p_miss].pivot(index="method", columns="repeat", values=metric)
                result = test_cell(loss_fn(cell.to_numpy()), cell.index.to_numpy())
                block.append({"metric": metric, "mechanism": mechanism, "p_miss": p_miss, **result})
        block = pd.DataFrame(block)
        block["p_holm"] = holm(block["p"].to_numpy())
        block["significant"] = block["p_holm"] < ALPHA
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def latex_table(tests, metric):
    """Render one metric's winners as a LaTeX table, with significant cells shaded green.

    Args:
        tests (pd.DataFrame): Output of run_tests.
        metric (str): Metric key.

    Returns:
        str: A complete table environment.
    """
    name = METRICS[metric][0]
    sub = tests[tests["metric"] == metric]
    props = sorted(sub["p_miss"].unique())
    lines = [r"\begin{table*}", r"  \centering", r"  \small",
             r"  \begin{tabular}{l" + "c" * len(props) + "}", r"    \hline",
             r"    \textbf{Mechanism} & " + " & ".join(f"${p:.1f}$" for p in props) + r" \\", r"    \hline"]
    for mechanism in MECHANISMS:
        cells = []
        for p_miss in props:
            row = sub[(sub["mechanism"] == mechanism) & (sub["p_miss"] == p_miss)].iloc[0]
            label = SHORT_NAMES.get(row["winner"], row["winner"])
            cells.append(rf"\cellcolor{{green!30}}{label}" if row["significant"] else label)
        lines.append(f"    {mechanism} & " + " & ".join(cells) + r" \\")
    criterion = r"lowest mean $|C_{\mathrm{IQR}} - 0.5|$" if metric == "iqr_coverage" else f"lowest mean {name}"
    lines += [r"    \hline", r"  \end{tabular}",
              rf"  \caption{{Method with the {criterion} in each mechanism--fraction cell. "
              r"Green cells mark a significant win over the runner-up (paired $t$-test over the 30 shared "
              rf"realizations, Holm--Bonferroni corrected across the 24 cells, $\alpha = {ALPHA}$).}}",
              rf"  \label{{tab:significance-{metric.replace('_', '-')}}}", r"\end{table*}", ""]
    return "\n".join(lines)


def main(results_dir=RESULTS_DIR, table_dir=TABLE_DIR):
    """Write paper_a/results/significance.csv and one LaTeX table per metric.

    Args:
        results_dir (str): Folder holding scores.csv.
        table_dir (str): Folder for the generated .tex tables.

    Returns:
        list[str]: Paths of the written files.
    """
    tests = run_tests(pd.read_csv(os.path.join(results_dir, "scores.csv")))
    os.makedirs(table_dir, exist_ok=True)
    paths = [os.path.join(results_dir, "significance.csv")]
    tests.to_csv(paths[0], index=False, float_format="%.6g")
    for metric in METRICS:
        paths.append(os.path.join(table_dir, f"significance_{metric}.tex"))
        with open(paths[-1], "w") as f:
            f.write(latex_table(tests, metric))
    return paths


if __name__ == "__main__":
    for path in main(*sys.argv[1:]):
        print(path)
