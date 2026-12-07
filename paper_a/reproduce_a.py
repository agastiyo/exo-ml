"""Reproduce every number, table and figure in Paper A, in order.

Run from the repo root, in the exo-ml environment:

    python -m paper_a.reproduce_a                  # full pipeline (validation takes ~7 h)
    python -m paper_a.reproduce_a --from-run paper_a/output/validation/20261003_014315
                                                   # skip the validation run, rebuild everything from an existing run

Steps:
  1. Data preparation (only with --prep, or if data/cleaned/ is missing; needs data/raw/).
  2. Validation run   → paper_a/output/validation/<YYYYMMDD_HHMMSS>/  (skipped with --from-run)
  3. Figures          → paper_a/figures/validation_{rmse,eig_l2,iqr_coverage}.png
  4. Export           → paper_a/results/{scores,summary}.csv, config.json
  5. Significance     → paper_a/results/significance.csv, paper_a/tables/significance_*.tex
  6. RSHM diagnostic  → paper_a/results/rshm_flattening.csv, paper_a/figures/rshm_flattening.png
                        (a few minutes; skipped with --skip-rshm)

Afterwards, `git status paper_a/` shows whether anything differs from the committed numbers.
The results of record come from run 20261003_014315.
"""
import argparse
import os
import time

FIGURE_DIR = "paper_a/figures"
CLEANED = ("data/cleaned/STELLARHOSTS.csv", "data/cleaned/gaia_stars.csv")


def _step(title):
    print(f"\n=== {title} ===", flush=True)
    return time.time()


def _done(start):
    print(f"    done in {(time.time() - start) / 60:.1f} min", flush=True)


def main(from_run=None, prep=False, skip_rshm=False):
    """Run the Paper A pipeline.

    Args:
        from_run (str | None): Existing validation run folder; skips the validation run.
        prep (bool): Re-run data cleaning even if data/cleaned/ exists.
        skip_rshm (bool): Skip the RSHM eigenvalue diagnostic.

    Returns:
        str: The validation run folder the outputs were built from.
    """
    assert os.path.isdir("paper_a") and os.path.isdir("src"), "Run from the repo root."

    if prep or not all(os.path.exists(p) for p in CLEANED):
        from src.data_prep import clean_gaia, clean_stellarhosts
        t = _step("1. Data preparation")
        clean_stellarhosts.main()
        clean_gaia.main()
        _done(t)

    if from_run is None:
        from paper_a import run_validation
        t = _step("2. Validation run (hours)")
        run_dir = run_validation.main()
        _done(t)
    else:
        assert os.path.isdir(from_run), f"No run folder at {from_run}"
        run_dir = from_run
        print(f"\nUsing existing run {run_dir}")

    from paper_a import export_results, plot_validation, significance

    t = _step("3. Figures")
    for path in plot_validation.plot_run(run_dir, FIGURE_DIR):
        print(f"    {path}")
    _done(t)

    t = _step("4. Export results")
    for path in export_results.main(run_dir):
        print(f"    {path}")
    _done(t)

    t = _step("5. Significance tests")
    for path in significance.main():
        print(f"    {path}")
    _done(t)

    if not skip_rshm:
        from paper_a import rshm_diagnostics
        t = _step("6. RSHM diagnostic")
        rshm_diagnostics.main()
        _done(t)

    print("\nCompare with the committed numbers: git status paper_a/")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce Paper A's numbers, tables and figures.")
    parser.add_argument("--from-run", help="existing validation run folder; skips the hours-long run")
    parser.add_argument("--prep", action="store_true", help="re-run data cleaning from data/raw/")
    parser.add_argument("--skip-rshm", action="store_true", help="skip the RSHM diagnostic")
    args = parser.parse_args()
    main(args.from_run, args.prep, args.skip_rshm)
