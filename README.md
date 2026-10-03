# SWRF-Impute

**Stochastic Weighted Random Forest imputation for stellar-host catalogs.**

This repo holds the code for two papers:

- **Paper A (methods, *Astronomy and Computing*)**: SWRF-Impute and the RSHM missingness mechanism, validated on a synthetic stellar-host population. Code is in `src/`.
- **Paper B (science)**: population PCA of the NASA STELLARHOSTS catalog. Code is set aside in `paper_b/` and not maintained yet.

---

## Repo layout

```
src/
├── run_validation.py    Entry point: mechanisms × repeats × missingness levels → scores → .npz
├── masks.py             mcar_mask, mar_mask, mnar_mask, rshm_mask
├── imputers.py          7 imputers + impute_all (standardization lives here)
├── metrics.py           rmse, eig_log_l2, iqr_coverage
├── swrf.py              SWRF_Impute, the algorithm
├── knnxkde.py           Vendored kNNxKDE (Lalande & Doya 2023, one patch disclosed in header)
├── data.py              Synthetic population, physical bounds, catalog missingness rates
├── plot_validation.py   Plots for one run folder
└── data_prep/
    ├── clean_stellarhosts.py   Raw NASA archive export → one row per host
    └── clean_gaia.py           Raw Gaia DR3 → gaia_stars.csv (complete whole stars)
paper_b/                 Paper B code (set aside)
data/cleaned/            STELLARHOSTS.csv, gaia_stars.csv
output/validation/<YYYYMMDD_HHMMSS>/   config.json, {MCAR,MAR,MNAR,RSHM}.npz, plots
```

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

Dependencies are pinned in `requirements.txt`: `conda create -n exo-ml python=3.13 && conda activate exo-ml && pip install -r requirements.txt`. Run everything from the repo root.

1. Data preparation. Only needed if `data/cleaned/` is missing; the raw files go in `data/raw/`.
   ```bash
   python -m src.data_prep.clean_stellarhosts
   python -m src.data_prep.clean_gaia
   ```
2. Validation. This takes hours: MICE and the SWRF forests dominate the run time.
   ```bash
   python -m src.run_validation
   ```
   Settings (repeats, missingness levels, seed) are at the top of `src/run_validation.py`. Imputer hyperparameters are at the top of `src/imputers.py`. Both are recorded in each run's `config.json`.
3. Plots.
   ```bash
   python -m src.plot_validation output/validation/<YYYYMMDD_HHMMSS>
   ```

## Citing

If you use this code, please cite the *Astronomy and Computing* paper (in preparation).
