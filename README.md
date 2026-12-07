# SWRF-Impute

**Stochastic Weighted Random Forest imputation for stellar-host catalogs.**

This repo holds the code and LaTeX for three papers:

- **Paper A (methods, *Astronomy and Computing*)**: SWRF-Impute and the RSHM missingness mechanism, validated on a synthetic stellar-host population. In `paper_a/`.
- **Paper B (science)**: do known stellar-parameter / planet-occurrence correlations hold up after the NASA STELLARHOSTS catalog is imputed? In `paper_b/` (just started).
- **Paper C (science)**: population PCA of STELLARHOSTS. In `paper_c/`.

---

## Repo layout

Code that more than one paper uses lives in `src/`; code that only one paper uses lives in that paper's folder. Each paper folder also holds its figures and tables, and a `tex_files/` folder with `main.tex` and `ref.bib`. Run everything from the repo root.

```
data/                    raw/ (ignored), cleaned/ (STELLARHOSTS.csv, gaia_stars.csv, gaia_arrays/), unused/ (ignored)
src/                     shared code
├── swrf.py              SWRF_Impute, the algorithm
├── data.py              Feature names, physical bounds, the STELLARHOSTS loader, synthetic population, catalog missingness rates
└── data_prep/
    ├── clean_stellarhosts.py   Raw NASA archive export → one row per host
    └── clean_gaia.py           Raw Gaia DR3 → gaia_stars.csv (complete whole stars)
paper_a/                 Paper A (Elsevier elsarticle; build with latexmk)
├── tex_files/          main.tex  ref.bib  elsarticle-harv.bst  (uses ../figures, ../tables)
├── figures/  tables/  reviews/
├── run_validation.py    Entry point: mechanisms × repeats × missingness levels → scores → .npz
├── masks.py             mcar_mask, mar_mask, mnar_mask, rshm_mask
├── imputers.py          7 imputers + impute_all (standardization lives here)
├── metrics.py           rmse, eig_log_l2, iqr_coverage
├── knnxkde.py           Vendored kNNxKDE (Lalande & Doya 2023, one patch disclosed in header)
├── plot_validation.py   Paper figures (one 2×2 figure per metric) for one run folder
├── export_results.py    Run folder → tracked results/ CSVs
├── significance.py      Winner-vs-runner-up paired t-tests → results/significance.csv + tables/
├── rshm_diagnostics.py  RSHM eigenvalue diagnostic (paper appendix)
├── results/             scores.csv (every repeat), summary.csv (mean ± std), config.json — the numbers behind the paper
└── output/validation/<YYYYMMDD_HHMMSS>/   config.json, {MCAR,MAR,MNAR,RSHM}.npz (ignored)
paper_b/                 Paper B: tex_files/ (main.tex stub, ref.bib), README
paper_c/                 Paper C: tex_files/ (main.tex skeleton, ref.bib), figures/, PCA scripts (stellarhost_PCA*.py, pca.py,
                         impute_visualizer.py, gaia_data_histograms.py), legacy/ (old combined preprint),
                         output/pca/ (ignored)
```

LaTeX builds go to `tex_files/output/` (logs and aux) with the PDF copied to `tex_files/pdfs/`; both are ignored. From the command line: `latexmk -cd -pdf -outdir=output paper_a/tex_files/main.tex`.

## Interfaces

Every function of each kind has the same shapes:

| Kind | Call | Returns |
|---|---|---|
| Mask | `mask_fn(X, prop_missing, rng)` | `X_masked (N', P)`, `mask (N', P)` bool, `rows (N',)` kept-row indices |
| Imputer | `impute_<name>(X, [bounds], [rng])` on standardized `X (N, P)` | ensemble `(K, N, P)`; K = 1 for deterministic methods, 20 otherwise |
| Metric | `metric(X_true, ensemble, mask, rows)` | `float` |

For MCAR, MAR and MNAR, `rows` is every row. RSHM deletes the least detectable rows, so `rows` holds the survivors and the metrics compare against `X_true[rows]`.

## Validation design

- **Data.** N = 500 synthetic hosts, P = 9 features: `sy_pnum, sy_snum, st_teff, st_rad, st_mass, st_met_FeH, st_lum, st_logg, st_age`. Stellar parameters are whole Gaia DR3 stars, drawn without replacement from the 1,133 with every parameter observed (spectroscopic [Fe/H]), so their joint scatter is real. Planet and star counts are Poisson draws, and [Fe/H] grows with planet count.
- **Mechanisms.**
  - **MCAR:** uniform.
  - **MAR:** driven by a random trigger column.
  - **MNAR:** extreme values are more likely to be missing.
  - **RSHM:** Malmquist bias plus detection-method favourability, calibrated to STELLARHOSTS column missingness, with row deletion. Only RSHM protects the count columns.
- **Methods.** Mean, Median, KNN, MissForest, MICE (statsmodels PMM, 5 chains), kNNxKDE, SWRF-Impute (5 pooled chains). Each stochastic method returns 20 draws.
- **Standardization.** `impute_all` z-scores the masked matrix once and maps SWRF's physical bounds into the same units. Results are returned in original units, and observed cells round-trip exactly.
- **Metrics.**
  - **RMSE:** of the mean over draws, on masked cells, in population z-units.
  - **EigL2:** the log-L2 distance between the true correlation-matrix eigenvalues and the eigenvalues computed on each draw and then averaged (Rubin pooling).
  - **IQR coverage:** of the true values by the cell-wise 25–75% range of the draws. Stochastic methods only.
- **Seeds.** Each mask depends only on (seed, repeat, level), so every method sees the same masked matrix. A separate stream drives the methods.

## Reproduce Paper A

Run either command from the repo root:

```bash
python -m paper_a.reproduce_a
```

The full pipeline, including the validation run (about 7 hours).

```bash
python -m paper_a.reproduce_a --from-run paper_a/output/validation/20261003_014315
```

Rebuilds every figure, table and result from the run of record in a few minutes.

## Citing

If you use this code, please cite the *Astronomy and Computing* paper (in preparation).

## AI use

AI tools assisted with coding and repository file management. The authors developed the research question, methodology, experimental design, testing, interpretation, and analysis.
