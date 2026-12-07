# Simulated Peer Review: *Physics-Aware Imputation for Astrophysical Datasets with Structured Missingness*

- **Manuscript**: `paper/pdfs/swrf_methods.pdf` (draft of 2026-10-05, 30 pp.), Gaur & Kemball
- **Mode**: ARS `academic-paper-reviewer`, full mode (5-member panel + editorial synthesis)
- **Review date**: 2026-10-24, Round 1
- **Ground rules for this review**: the reviewers read only this PDF. The code is assumed to be public, so they do not penalize unavailable code, but they do expect the paper to stand on its own.

---

## Phase 0: Field Analysis and Reviewer Configuration

| Item | Assessment |
|---|---|
| Primary discipline | Astrostatistics / astroinformatics (missing-data methodology) |
| Secondary discipline | Exoplanet host-star demographics, statistical missing-data theory (Rubin framework) |
| Paper type | Methods paper with a simulation benchmark |
| Paradigm | Quantitative, simulation-based validation against known ground truth |
| Venue (inferred from AASTeX) | AAS journal (AJ / ApJS) methods track. Alternative fits: *RAS Techniques & Instruments*, *Astronomy & Computing* |
| Maturity | Complete draft. Internally consistent numbers, clear structure, honest limitations section |

**Panel:**

| Role | Configured identity |
|---|---|
| **EIC** | Scientific editor for an AAS journal handling astrostatistics/methods papers. Judges novelty relative to the general statistics literature, and whether the astronomy claims are earned. |
| **R1 (Methodology)** | Statistician working on multiple imputation and simulation design (MICE, proper imputation, calibration scoring). Checks whether the benchmark supports causal claims about *why* the method works. |
| **R2 (Domain)** | Stellar astrophysicist with Gaia DR3 Apsis and exoplanet-host characterization experience. Checks whether the synthetic population and RSHM are astrophysically faithful. |
| **R3 (Perspective)** | ML researcher in tabular uncertainty quantification and data-centric benchmarking (healthcare/earth-science imputation). Checks transferability, practical adoption, and benchmark hygiene. |
| **DA (Devil's Advocate)** | Tests the core argument chain: *bounds → reach the tails → better accuracy under MNAR → recommend for stellar-host catalogs → generalize to physical data.* |

> Normally this card is shown for confirmation before Phase 1 runs. Here the panel ran in a single pass. If you want different personas (e.g., a harsher venue, or an ML-conference reviewer), say so and the affected reports can be re-run.

### Sprint contract (reviewer_full/v1), paraphrased before reading

| Dim | What each reviewer looked for | Block if | Warn if |
|---|---|---|---|
| D1 Methodology rigor | Design isolates the claimed effects; fair baselines; adequate metrics and tests | A central claim cannot be tested by the design as built | Missing controls, effect sizes, or diagnostics |
| D2 Domain accuracy | Gaia/archive data used correctly; prior work represented accurately | Factual error that changes conclusions | Unvalidated realism claims; missing key prior art |
| D3 Argumentative coherence | Mechanism story matches the algorithm; claims scaled to evidence | Stated mechanism contradicted by the method's own definition | Overreach in abstract or conclusions |
| D4 Cross-disciplinary relevance | Generalization claims substantiated; accessible to statisticians | Generalization asserted as a finding | Generalization weakly argued |
| D5 Writing and structure | Clarity, figures, tables, typos | — | Recurrent errors or inaccessible figures |

---

## Phase 1: Independent Reports

### EIC Report

**Recommendation**: Major Revision · **Confidence**: 4

**Summary.** The manuscript introduces SWRF-Impute, a MissForest-family imputer that (i) initializes missing values uniformly within physical bounds, (ii) redraws them from bound-truncated normals whose width is the intra-forest standard deviation, (iii) down-weights incomplete training rows, and (iv) pools independent chains into a multiple-imputation ensemble. It also introduces RSHM, a mask generator meant to mimic the selection-driven missingness of the NASA Exoplanet Archive STELLARHOSTS table. On a 500-star synthetic population drawn from Gaia DR3, SWRF wins 18/24 RMSE cells (13 significant) and all MNAR/RSHM cells. The paper is well organized and unusually candid in its limitations (§7.6), and the significance-testing protocol is a cut above typical astro benchmarks. The weak point is the gap between what is tested and what is claimed. The paper attributes the advantage to physical bounds but cannot isolate them. RSHM is described as "reproducing" the catalog's missingness but is never compared against it. And the headline recommendation for real stellar-host catalogs rests entirely on synthetic data. These problems can all be fixed, which is why this is Major Revision and not Reject.

**Strengths**
- **S1. Clear problem framing.** §1.1–1.3 (pp. 1–3) explain why selection makes catalog missingness MNAR and why complete-case analysis fails (12% complete rows, p. 2). This is a real, under-addressed problem in astronomy.
- **S2. Careful benchmarking.** Shared masks across methods, 30 realizations, paired tests with Holm correction (§5.3.3, App. D), and matched forest settings between MissForest and SWRF (Table 4).
- **S3. Transparency.** Seeds, hardware, wall time (App. C), the kNN×KDE bug fix (fn. 6, p. 15), and release of per-realization scores.
- **S4. Self-aware discussion.** §7.2 correctly says the RSHM EigL2 ranking is not evidence of recovering deleted stars. §7.6 names the missing ablation.

**Weaknesses**
- **W1. Novelty is positioned against an incomplete prior-art picture (Major).** The "gap" statement in §1.4 (p. 3) says there is "no general-purpose imputer that can leverage the physical bounds." Several widely used tools already do this. Amelia II has a `bounds` argument for logical bounds on imputations. scikit-learn's `IterativeImputer` takes `min_value`/`max_value`, and with `sample_posterior=True` it draws from a normal truncated to those bounds, which is essentially the stochastic step of Eq. 15 for estimators that return a predictive std. R `mice` offers `method="rf"` (Doove et al. 2014) and post-processing to squeeze imputations into a range. *Suggestion*: restate the contribution precisely: uniform-within-bounds initialization, intra-forest σ as draw width, observed-count row weighting, multi-chain pooling. Then cite and compare against these tools.
- **W2. Headline recommendation exceeds the evidence (Major).** The abstract and §7.5/§8 recommend SWRF "for imputing stellarhost catalogs." No real catalog is imputed or validated in the paper. *Suggestion*: either add a real-data validation (see R3-W1), or rephrase as "on a synthetic population designed to resemble…".
- **W3. Scope of the generalization claim (Minor).** The abstract's "expect its advantage to extend to other physical datasets" is labeled as an expectation, which is fine. But §7.5 then argues for it ("already holds under two differently constructed value-dependent mechanisms"), and that argument depends on RSHM being genuinely MNAR, which the DA disputes.

**Venue fit**: Good for an AAS methods paper, provided the stellar-host recommendation is backed by real data. Without that, a statistics/ML-methods venue would want a broader benchmark (multiple datasets), and an astronomy venue would want a science demonstration.

---

### Reviewer 1 (Methodology)

**Recommendation**: Major Revision · **Confidence**: 5

**Summary.** The benchmark is reproducible and the paired-testing protocol is sound. But the design cannot answer the question the paper most wants to answer, which is *why* SWRF wins. Its uncertainty claims ("Rubin-poolable") are asserted rather than validated. Several metric and testing choices also limit how far the results can be read.

**Strengths**
- **S1.** Shared masks across methods enable paired comparison (§5, p. 13). This is the correct design.
- **S2.** Holm–Bonferroni within each metric, with the winner/runner-up test fully specified (App. D).
- **S3.** Reports calibration, not only accuracy. IQR coverage targeting 0.5 is a clean, interpretable first check (§5.3).

**Weaknesses**

- **W1. No ablation, and no stochastic-RF control. The source of the advantage is unidentified (Critical).** SWRF differs from MissForest in four ways (§7.4) and from MICE in model class too (RF vs. OLS+PMM). §7.1 says pooling 20 draws "lowers RMSE by itself" but that this "is present for MICE and kNN×KDE as well." That reasoning doesn't hold: neither of those is a stochastic *random-forest* imputer, so the comparison confounds model class with stochasticity. Pooling 20 draws from 5 chains is a form of bagging over imputations. A MissForest averaged over 20 seeds, or `mice` with `method="rf"`, could plausibly close most of the RMSE gap. *Required*: (a) the ablation already promised in §7.6 (mean-fill init; no truncation; α = 0; single chain; β = 0); (b) at least one stochastic RF baseline (mice-rf, missRanger with PMM, or miceforest); (c) MissForest averaged over K seeds as the "pooling-only" control.

- **W2. "Rubin-poolable" is never tested (Major).** The validation uses only the pooled point estimate Q̄ (§3.4.1, p. 11). The total variance T, which is the whole point of Rubin's rules, is never evaluated. Proper multiple imputation needs draws that reflect parameter uncertainty. SWRF's post-burn-in ensemble is 5 chains × 4 snapshots, and by the stated schedule (T = 4, K_draw = 3, burn-in 8) three of each chain's four retained snapshots come from the *same* trained forest f̂⁽⁴⁾. Between-imputation variance B is therefore likely underestimated, which is consistent with the under-coverage under MCAR/MAR/MNAR. *Required*: estimate some downstream estimands (column means, a regression slope such as [Fe/H] on sy_pnum, the leading eigenvalue) with Rubin's rules and report 95% CI coverage over the 30 realizations. Otherwise drop "Rubin-poolable" from the abstract-level claims.

- **W3. Intra-forest σ estimates estimator variance, not predictive variance (Major).** Eq. 14 uses the spread of tree predictions. Wager et al. (2014), cited on p. 10, concerns confidence intervals for the *forest's prediction*, not prediction intervals for a new observation. Tree disagreement omits the residual (noise) variance, so with β = 1 the draws should be too narrow. That is what Fig. 4 shows (0.42–0.47 under MCAR/MAR, falling to 0.32 under MNAR). *Suggestion*: use quantile regression forests (Meinshausen 2006) or OOB-residual variance, or calibrate β. Discuss this as the likely cause of the under-coverage.

- **W4. No convergence diagnostics; burn-in looks short (Major).** Initialization is deliberately far from the data. For example, the log L lower bound is −4, so Eq. 8 draws from roughly U(−4, ≈ 2x̄+4). Yet only ~2.7 iterations are discarded, against 10 burn-in cycles for MICE. *Suggestion*: show trace plots or a between/within-chain diagnostic (R̂) for imputed means and for EigL2 across iterations, and a sensitivity run with T = 10.

- **W5. Effect sizes, coverage, and the scope of the tests (Major).**
  - (a) Tables 5–7 report only winners and significance. Fig. 2 suggests the RMSE gaps between SWRF, MICE and MissForest are often a few hundredths of a standardized unit. Report the mean paired difference with 95% CI so readers can judge practical significance.
  - (b) Testing only winner vs. runner-up, with both chosen from the same data, means claims like "MICE … significantly better calibrated [than SWRF] under MNAR at p_miss ≥ 0.3" (§7.5) were not directly tested whenever the runner-up was kNN×KDE. Report SWRF-vs-each pairwise tests.
  - (c) The p-values reflect mask-to-mask variability for one fixed population (seed 42). They do not cover population sampling. Add population resamples (e.g., 5 different 500-star draws from the 1,133-star pool).

- **W6. Metric design (Minor–Major).**
  - (a) RMSE and IQR coverage are pooled over all features, including the two integer count features under MCAR/MAR/MNAR. Coverage of an integer truth by a continuous IQR behaves differently, and this alone may explain why SWRF's coverage differs between RSHM (counts never masked) and the other mechanisms. Report per-feature RMSE and coverage.
  - (b) A single 50% level is weak. Add coverage at 80/95%, interval width (sharpness), and a proper score such as CRPS.
  - (c) EigL2 (Eq. 29): the log scale gives the trailing eigenvalues of near-degenerate stellar relations as much weight as the leading ones, so the metric may be dominated by a few outlier stars. Report the spectrum itself, or a leading-k variant.
  - (d) Clarify whether C in Eq. 29 is re-centered after RSHM row deletion. The text standardizes with full-population moments, so for X_R, XᵀX/(N−1) includes a mean-shift term. Also state whether the denominator uses N or |R|.

- **W7. Baseline fairness (Minor).** KNN (k = 5) and kNN×KDE are untuned. The kNN×KDE column-mean fallback for no-donor patterns (fn. 6) almost certainly fires more often as p_miss rises, because complete-case donors for each pattern disappear. That would mechanically produce the collapse at p_miss = 0.6 in Figs. 2–4. Report the fraction of cells that hit the fallback per setting. MICE uses linear OLS on raw R⋆ and M⋆, which are heavily skewed. A log-transformed MICE is the fairer comparator. Table 4 labels MICE's max_iter "EM iterations"; MICE is not EM.

---

### Reviewer 2 (Domain: Stellar Astrophysics / Gaia)

**Recommendation**: Major Revision · **Confidence**: 4

**Summary.** Using whole Gaia DR3 stars as ground truth (rather than independently sampled marginals) is a good choice. But the pool that results from requiring GSP-Spec metallicity is unlikely to resemble exoplanet hosts. The near-deterministic relationships among FLAME/GSP-Phot outputs are not discussed, and they favor tree-based learners. RSHM's physical model has sign and observable issues that an astrophysics referee will catch. The prior-art section omits standard tools.

**Strengths**
- **S1.** Whole-star sampling keeps real covariance and measurement scatter (§2.3, Table 3). This is better than sampling marginals or a parametric model.
- **S2.** Physical bounds in App. B are derived from the hydrogen-burning limit and the age of the Universe, not from the data, and the reason is stated well (p. 27).
- **S3.** Restricting the work to stellar parameters, and positioning it against Lalande et al. (2024) for planets, is well argued (§1.1, p. 2).

**Weaknesses**

- **W1. The synthetic population's resemblance to exoplanet hosts is asserted, not shown (Major).** §2.3 (p. 7) says the population is "constructed to reflect the distributional properties of real exoplanet host stars." The 1,133-star pool is set by the GSP-Spec requirement (1,901 values, Table 2), which needs bright RVS spectra. That selects bright stars and, in Gaia DR3, a large fraction of giants. Known hosts are predominantly FGK/M dwarfs. In addition, "a single partition" of the bulk download is a contiguous HEALPix patch, not a random sky sample. *Required*: overlay the 500-star population on the STELLARHOSTS distributions (Kiel diagram of T_eff vs. log g, and marginals of R⋆, M⋆, [Fe/H], age). State the giant fraction, and either restrict to dwarfs or justify the mix.

- **W2. Derived-parameter structure in the ground truth (Major).** §2.3 says "no column is an exact function of the others." As we understand the DR3 FLAME products, lum_flame comes from G photometry, a bolometric correction and distance, and mass_flame and age_flame come from isochrone interpolation in (T_eff, L), assuming solar metallicity. So M⋆ and age are close to deterministic functions of two other columns. Random forests learn such functions easily, and linear MICE cannot, so the benchmark may be structurally favorable to RF methods. Mixing radius_gspphot with lum_flame also creates an internally inconsistent Stefan–Boltzmann relation. *Suggestion*: document the Apsis dependency graph, and show that the RF advantage persists (or doesn't) when a non-derived subset is used. In the paper, replace "no exact function" with an accurate description.

- **W3. RSHM's physical model (Major).**
  - (a) Eqs. 19–21 combine to L = −2 z_lum + z_rad + z_mass. On the main sequence, z_lum, z_rad and z_mass are strongly positively correlated, so the terms largely cancel for dwarfs. The score then tracks residuals from the mass–luminosity–radius relation (evolved stars, outliers, Gaia fit failures), not faintness. This should be shown, e.g., L against T_eff, and the properties of deleted rows.
  - (b) Malmquist bias and follow-up priority are driven by *apparent* magnitude, but RSHM uses intrinsic luminosity with no distance term. Gaia gives parallaxes, so an apparent-magnitude term is available.
  - (c) "Transit hosts tend to be luminous and small" (§4.3.2, p. 12) conflates apparent brightness, which helps photometric precision, with intrinsic luminosity, which hurts transit depth through larger radius at fixed T_eff.
  - (d) Eq. 22's metallicity rule is reasonable, but the archive also contains many transit hosts with spectroscopic follow-up (e.g., CKS, Petigura et al. 2017, already cited). Note this caveat.

- **W4. Missing prior art (Major).**
  - Bounded/stochastic imputation: Amelia II (Honaker, King & Blackwell 2011), sklearn IterativeImputer, mice-rf (Doove et al. 2014), missRanger/miceforest.
  - MNAR-specific general methods: δ-adjustment / pattern-mixture sensitivity analysis (van Buuren, *Flexible Imputation of Missing Data*), selection models (Heckman-type), not-MIWAE (Ipsen et al. 2021).
  - Astronomy: the extensive literature on censored/truncated data, survival analysis with upper limits (Feigelson & Nelson 1985; Isobe et al. 1986), and Kelly (2007) on measurement error and censoring. Astronomers will ask how SWRF relates to treating faint-end non-detections as censored data.

- **W5. Synthetic injection details (Minor).** Eq. 4 shifts [Fe/H] by 0.2|[Fe/H]|·N_p, so solar-metallicity stars get no shift and the sign of the effect depends on |[Fe/H]|. The observed correlation is in occurrence (P ∝ 10^{β[Fe/H]}, Fischer & Valenti 2005), not a per-planet additive shift. Because sy_pnum is otherwise independent noise, the count features add mostly unpredictable cells to the RMSE pool. State this explicitly, or report results on the seven stellar features only.

- **W6. MSC log g (Minor).** §7.6 notes that logg_msc1 assumes an unresolved binary for every source. That makes it a poor single-star surface gravity. Either use logg_gspphot or justify the choice in §2.2, not only in Limitations.

---

### Reviewer 3 (Perspective: ML / Uncertainty Quantification / Benchmarking)

**Recommendation**: Major Revision · **Confidence**: 4

**Summary.** The paper is readable for non-astronomers and borrows good practice from clinical imputation benchmarking (Toye et al. 2025). Its main value to other fields would be a clean recipe for "physics-bounded MI with RF," but the evidence is one synthetic dataset, and the paper skips the cheapest real-missingness validation that its own data allows.

**Strengths**
- **S1.** It motivates realistic masks with evidence that artificial masks overstate performance (§1.4, p. 4). Many imputation papers skip this.
- **S2.** The design is domain-agnostic in principle: domain knowledge enters only through bounds (§1.4).
- **S3.** The RSHM EigL2 decomposition (App. E, Eqs. E4–E5) is a useful diagnostic for separating selection effects from imputation effects, and could transfer to other selection-biased settings.

**Weaknesses**

- **W1. A real-missingness validation is available and unused (Major).** The archive is multi-reference (47,048 rows for 5,008 hosts, App. A), and most hosts have Gaia DR3 cross-matches. Both give genuine held-out truth under *real* MNAR:
  - (i) For hosts whose selected row lacks a parameter that another reference provides, impute it and compare to the other reference.
  - (ii) Compare imputed T_eff, R⋆ and L against the hosts' own Gaia DR3 values, allowing for a calibration offset.

  Either would test both RSHM's realism and SWRF's real-world accuracy. This is the most valuable single addition the paper could make.

- **W2. One dataset, N = 500, P = 9 (Major).** The generalization claim (§7.5) cannot be supported from one table. Two or three additional bounded physical datasets would turn the expectation into evidence: e.g., Hypatia (already cited via Zammit et al. 2024), a galaxy catalog with flux limits, or a non-astro sensor dataset with detection limits. A scaling test (N = 5,000 hosts; P ≈ 16) would also show feasibility. Alternatively, narrow the claim.

- **W3. Practical adoption details are missing (Minor).** Per-method runtimes are not reported, only totals (App. C: 6.7 h for all methods). Users need SWRF's cost per imputation and how it scales with N, P, M and K. Guidance on choosing α, β and the bounds (both fixed at 1, §7.6), and what happens when the bounds are wrong or too loose, is also missing. A sensitivity sweep over β, at least, would directly address the calibration findings.

- **W4. Row-deletion estimand (Minor).** Including row deletion in RSHM changes the estimand from "complete this catalog" to "recover the population." No imputer can do the second. §7.2 acknowledges this but still calls RSHM EigL2 "a useful measure." Report EigL2 against X_R as the primary RSHM imputation metric, and keep the population comparison as a separate selection diagnostic.

- **W5. Accessibility (Minor).** Significance in Tables 5–7 is encoded only by green shading, which is lost in grayscale and hard to read for color-blind readers. Add a marker (*, bold). In Figs. 2–4, MICE (orange-red) and kNN×KDE (orange) are hard to tell apart.

---

### Devil's Advocate Report

**Strongest counter-argument (≈250 words).**
The paper's causal story is: *physical bounds let SWRF reach the tails where MNAR hides the missing values, so it is more accurate under MNAR.* The algorithm as defined in §3 cannot do this for its point estimates. Each WRF f̂ₚ is trained only on rows where feature p is observed (Eq. 12), so its prediction μ (Eq. 13), being an average of tree predictions that are themselves averages of observed target values, is confined to the observed range of feature p. The truncated-normal draw (Eq. 15) adds zero-mean noise of width βσ around μ. RMSE is computed on the pooled mean of 20 draws (§5.3), which converges back toward the average μ, within the observed range. Truncation pulls that mean away from μ only when μ ± βσ actually reaches a bound. The paper itself notes (§7.6) that the bounds "lie close to the data for only some features" (e.g., T_eff ≥ 2000 K, log L ≥ −4). In effect, the bounds act only at initialization, and three iterations later the chain is driven by observed-range forests, exactly as in MissForest, which §1.3 (p. 3) criticizes for averaging "observed values in the leaves." So the bounds cannot plausibly explain the MNAR RMSE advantage. The more parsimonious explanation is that SWRF is a bagged, multi-chain random-forest imputer compared against one deterministic RF and one linear model. Ensembling over imputations reduces variance, and RF fits derived-parameter structure that OLS cannot. If that is right, the paper's main idea, physics-aware imputation, is not what the benchmark measured.

**Issue list**

| # | Severity | Dimension | Location | Issue |
|---|---|---|---|---|
| DA-1 | **CRITICAL** | D3 coherence | §1.3 p. 3; §3.2 p. 9; §7.1 p. 21 | The stated mechanism ("reach values beyond the observed range") is contradicted by the method's own definition for pooled point estimates. §7.1 still says the advantage is "most likely due to its physical bounds," and in the next sentence says this can't be isolated. Remove the attribution, or demonstrate it: report the fraction of imputed cells (and pooled means) outside the observed range, and how often truncation is active. |
| DA-2 | **CRITICAL** | D1/D2 | Abstract; §4.1; §4.5 p. 13 | RSHM is only partly MNAR. A cell's masking probability depends on the row's (lum, rad, mass) z-scores, not on its own value (except for those three features). When lum/rad/mass are observed in a row, missingness of T_eff, log g, age and [Fe/H] there is **MAR** given the observed data. RSHM also deletes the highest-score rows, which (per R2-W3a) are likely outliers. This may explain why *every* method has lower RMSE under RSHM (§6.1, unexplained). So the "two differently constructed value-dependent mechanisms" argument (§7.5) rests on one generic MNAR mask plus a largely-MAR mask with outlier removal. Quantify the MNAR share of RSHM-masked cells. |
| DA-3 | MAJOR | D3 | Abstract; §1.4; §8 | "Reproduces the selection-driven missingness of STELLARHOSTS": RSHM uses only the per-feature marginal rates b_p, averaged 50/50 with Φ(L) (Eq. 23). No comparison is made of RSHM's per-feature rates, co-missingness patterns, or missingness-vs-observable trends against the real catalog. |
| DA-4 | MAJOR | D3 | Abstract; §7.5 | Selective framing of calibration. The abstract says SWRF is "well calibrated under RSHM," but Table 7 shows MICE closer to 0.5 in 5 of 6 RSHM cells (one significantly), and SWRF wins only p = 0.6, not significantly. A neutral summary: *MICE is at least as well calibrated in nearly every setting.* |
| DA-5 | MAJOR | D3 | §4.1 | "Hyperparameter-free" RSHM. Unit weights on each z-score term, the 50/50 Φ/b_p average, the 50/50 row/cell budget split, the probit link, and the choice of three driver features are all fixed hyperparameters. Call them "fixed, untuned choices" and show sensitivity to at least the row/cell split. |
| DA-6 | MAJOR | D1 | App. E, p. 29 | The deletion shift \|g\| ≈ 1.1 is constant from p = 0.1 (25 rows deleted) to p = 0.6 (150 rows). Removing 5% of stars already shrinks the three smallest eigenvalues by about a factor of two (0.56–0.72 in log units). This points to a handful of extreme rows driving the trailing eigenvalues, so EigL2 (equal log weighting) is outlier-sensitive. The App. E diagnostic also uses one mask per fraction. |
| DA-7 | MINOR | D3 | §7.1 p. 21 | "Consistent, statistically significant advantage" on MNAR **and RSHM**: RSHM wins at p = 0.1 and 0.2 are not significant (Table 5). |
| DA-8 | MINOR | D3 | §3.5 p. 11 | "Physically plausible" initial values: U(−4, ≈5) in log L spans brown-dwarf limits to supergiants. These are bounded, not plausible. |

**Ignored alternative explanations**
1. Variance reduction from ensembling (bagging over imputations), not bounds.
2. RF's fit to derived Gaia relations (R2-W2), not missingness handling.
3. The kNN×KDE collapse at high p_miss caused by the column-mean fallback (R1-W7), not the method itself.
4. Coverage differences across mechanisms caused by integer count features (R1-W6a).

**Missing stakeholder perspectives**
- Downstream users who run occurrence-rate analyses. Does SWRF's imputation change a science result, such as the planet–metallicity slope that was injected in Eq. 4? The injected slope is a known ground truth that could be recovered and reported per method. That would be a ready-made "so-what" demonstration.

**Observations (not defects)**
- The paper's honesty in §7.2 and §7.6 is unusual and should be kept. The issues above are about making the abstract and conclusions match that honesty.
- The Q̄-for-RMSE convention is legitimate. It just means the RMSE comparison is a comparison of conditional-mean estimators, which is what DA-1 turns on.

**"So what?" test**: Partially passed. The problem matters. The benchmark shows SWRF is a strong RF-ensemble imputer, but not yet that *physics-awareness* is what makes it strong.

---

## Phase 2: Editorial Decision

### Decision: **Major Revision**

### Reviewer Summary

| Reviewer | Role | Recommendation | Confidence |
|---|---|---|---|
| EIC | AAS methods editor | Major | 4 |
| R1 | MI/simulation statistician | Major | 5 |
| R2 | Stellar astrophysics / Gaia | Major | 4 |
| R3 | ML/UQ benchmarking | Major | 4 |
| DA | Argument challenger | 2 CRITICAL, 4 MAJOR | — |

**Contract evaluation**: D3 (coherence) = **block** (DA-1). D1 (rigor) = warn (R1-W1, W2). D2 (domain) = warn (R2-W1, W2, W4). Triggered F1 (severity 90): reject or major revision. Also triggered F2 (majority: ≥2 mandatory dims warn or worse): major revision. Under Checkpoint Rule 4, the DA CRITICALs rule out Accept.

**Rubric scores (0–100)**

| Dimension | Weight | Score |
|---|---|---|
| Originality | 20% | 65 |
| Methodological rigor | 25% | 55 |
| Evidence sufficiency | 25% | 55 |
| Argument coherence | 15% | 60 |
| Writing quality | 15% | 72 |
| **Weighted** | | **≈ 60 → Major Revision band (50–64)** |

### Consensus Analysis

**[CONSENSUS-ALL]** The source of SWRF's advantage is not identified. An ablation and a stochastic RF baseline are needed (EIC-W1/W2, R1-W1, R2-W2, R3-W2, DA-1).

**[CONSENSUS-ALL]** Claims about RSHM's realism and the stellar-host recommendation exceed the synthetic-only evidence (EIC-W2, R2-W3, R3-W1/W4, DA-2/3).

**[CONSENSUS-4]** The uncertainty quantification needs stronger validation: Rubin-pooled inference, σ choice, multi-level coverage (R1-W2/W3/W6, R3-W3, DA-4). The EIC treats this as secondary to the attribution question.

**[CONSENSUS-4]** Prior art on bounded and stochastic imputation is missing (EIC-W1, R2-W4, R1-W1, R3 implicitly). The DA did not address literature.

### Disagreements

**1. Is DA-1 a fatal flaw or a framing error?**
- *DA*: CRITICAL, because the paper's namesake mechanism is contradicted by the algorithm.
- *R1*: Major. Ensemble RF imputation that is bounds-safe is still a contribution even if the bounds aren't the driver.
- *Type*: severity disagreement.
- *Resolution*: Required revision, not grounds for rejection. The algorithm and results are valid. The causal story isn't. The ablation (R1) plus an "outside-observed-range" statistic (DA-1) will either vindicate the bounds or force a reframing. Either outcome is publishable.

**2. Must the paper include real-data validation?**
- *R3*: Yes. It is cheap given the multi-reference archive and Gaia cross-match.
- *EIC*: Required only if the stellar-host recommendation is kept.
- *Resolution*: Required **if** the abstract keeps "We recommend SWRF-Impute for imputing stellarhost catalogs." Strongly suggested otherwise.

### Decision Rationale

All four reviewers recommend Major Revision, and the Devil's Advocate raised two CRITICAL issues, so Accept and Minor are excluded. Reject is also not warranted. The experimental infrastructure is sound and reproducible: shared masks, paired tests, released per-realization scores. The writing is clear, and the limitations section already names the main gap. The problems sit in the *inferential layer*: (i) attributing the accuracy gains to physical bounds when the algorithm's point estimates cannot leave the observed range and no ablation isolates the bounds; (ii) treating RSHM as a faithful, fully MNAR replica of the catalog without comparing it to the catalog; (iii) calling the ensemble "Rubin-poolable" without testing pooled inference. Each can be fixed with additional experiments the existing pipeline can run (ablation, stochastic-RF baselines, per-feature metrics, Rubin-coverage tests), plus one real-data check, or with honest rescoping of the claims. A revised version that does this would be a solid methods contribution to astronomy.

### Required Revisions (Must Fix)

| # | Item | Source | Severity | Section | Effort |
|---|---|---|---|---|---|
| R1 | Component ablation + stochastic-RF baselines (mice-rf / missRanger / miceforest) + K-seed-averaged MissForest | R1-W1, EIC-W1, DA-1 | Critical | §5.2, §6, §7.1 | 4–6 days (mostly compute) |
| R2 | Quantify whether the bounds matter: share of imputed cells and pooled means outside the observed range; how often truncation is active, per feature | DA-1 | Critical | §6, §7.1 | 1 day |
| R3 | Characterize RSHM: MNAR vs. MAR share of masked cells; properties of deleted rows; L-score distribution; comparison of per-feature and co-missingness rates against STELLARHOSTS | DA-2, DA-3, R2-W3 | Critical | §4, new figure | 2–3 days |
| R4 | Rescope claims in Abstract, §1.4, §7.5, §8 (bounds attribution, "reproduces," "hyperparameter-free," "well calibrated under RSHM," stellar-host recommendation) to match evidence | EIC-W2, DA-3/4/5/7 | Major | Abstract, §7, §8 | 1 day |
| R5 | Validate Rubin pooling: CI coverage for 2–3 estimands (incl. the injected [Fe/H]–N_p slope) | R1-W2, DA stakeholder | Major | new §6.x | 2 days |
| R6 | Synthetic-population realism: Kiel diagram / marginals vs. STELLARHOSTS, giant fraction, Apsis dependency structure | R2-W1, R2-W2 | Major | §2.3 | 1–2 days |
| R7 | Effect sizes with CIs, and SWRF-vs-each pairwise tests; ≥3 population resamples | R1-W5 | Major | §6.4, App. D | 1–2 days |
| R8 | Add the missing prior art (Amelia II bounds, sklearn IterativeImputer bounded posterior sampling, mice-rf, δ-adjustment/not-MIWAE, astronomical censoring literature) and restate the gap | EIC-W1, R2-W4 | Major | §1.3–1.4 | 1 day |

**Acceptance criteria (selected)**
- R1: A table shows the RMSE change for each removed component under MNAR and RSHM, and SWRF is compared against at least one stochastic RF imputer at matched K.
- R2: Per-feature numbers are reported. If below a few percent, §1.3/§3.2/§7.1 no longer claim that reaching beyond the observed range explains the results.
- R3: A figure or table compares RSHM's per-feature missingness rates against Table 1. The MNAR share of RSHM-masked cells is stated.

### Suggested Revisions (Should Fix)

| # | Item | Source | Priority |
|---|---|---|---|
| S1 | Real-missingness validation via multi-reference rows and/or Gaia cross-match (**required if the stellar-host recommendation is kept**) | R3-W1 | P1 |
| S2 | Replace intra-forest σ with a predictive-variance estimate (QRF/OOB), or sweep β | R1-W3, R3-W3 | P2 |
| S3 | Convergence diagnostics (trace / R̂) and a T = 10 sensitivity run | R1-W4 | P2 |
| S4 | Per-feature RMSE and coverage; 80/95% coverage, interval width, CRPS; report stellar-only results | R1-W6, R2-W5 | P2 |
| S5 | Primary RSHM EigL2 against X_R; clarify centering/denominator in Eq. 29; leading-k or outlier-robust EigL2 | R3-W4, R1-W6c/d, DA-6 | P2 |
| S6 | Report the kNN×KDE fallback rate; log-transform skewed features for MICE; tune k for KNN | R1-W7 | P2 |
| S7 | Additional bounded physical dataset(s) and a scaling test, or narrow the generalization claim | R3-W2 | P2 |
| S8 | Per-method runtime; guidance on choosing bounds/α/β; robustness to misspecified bounds | R3-W3 | P3 |
| S9 | Apparent-magnitude (parallax-based) Malmquist term in RSHM; fix the transit "luminous and small" wording | R2-W3b/c | P3 |
| S10 | Justify logg_msc1 vs. logg_gspphot in §2.2 | R2-W6 | P3 |

### Priority 3: Text and Formatting

- Typos and grammar: "measure values" (p. 2); "If the missing values lie beyond that range, so these methods cannot reach them" (p. 3); "specifically designed case-by-case for MNAR data are also viable options" (p. 3); "avaliable" (p. 7); "This encodes system with multiple stars" (p. 7); "ar stochastic" (p. 15); "Each of the K matrices are" (p. 15); "RMSE measures the distance of measured on the masked cells only" (p. 16); "he benchmark" (p. 21); "The length of these lists are" (p. 8).
- Notation: X_{i,p} is used for a *column* (§3.1, p. 8). Use X_{:,p} or x_p. "k draw steps" vs. K_draw (§3.3).
- "Hallucinations" (p. 4) is informal ML jargon in this context. Prefer "self-reinforcing imputations."
- Table 4: MICE "EM iterations (max iter)" → "cycles."
- Table 8: the log g unit row is broken across lines.
- Tables 5–7: add a non-color significance marker. Figs. 2–4: increase the contrast between the MICE and kNN×KDE colors.
- Give the code/data repository URL or DOI in App. C. "Released code" is cited four times with no location.

### Revision Roadmap

**Priority 1: Structural (≈ 2–3 weeks incl. compute)**
- [ ] R1 Ablation + stochastic-RF baselines
- [ ] R2 Outside-observed-range / truncation-activity statistics
- [ ] R3 RSHM characterization vs. the real catalog
- [ ] R5 Rubin-pooled CI coverage
- [ ] S1 Real-missingness validation (if keeping the stellar-host recommendation)

**Priority 2: Content (≈ 1–2 weeks)**
- [ ] R6 Population realism figure + Apsis dependency note
- [ ] R7 Effect sizes, pairwise tests, population resamples
- [ ] R8 Prior-art additions and restated gap
- [ ] S2–S7

**Priority 3: Text (≈ 2–3 days)**
- [ ] R4 Claim rescoping (do this *after* P1 results are in, since they decide the framing)
- [ ] S8–S10 and the Priority 3 text list above

**Total estimated effort**: 4–6 weeks.

### Closing

We encourage you to consider the reviewers' comments carefully and submit a substantially revised manuscript. The revised manuscript will undergo another round of review. The panel would especially like to see the ablation. If it shows that bounded initialization and truncation drive the MNAR advantage, the paper's thesis becomes much stronger. If it does not, the paper can be reframed honestly as a strong ensemble-RF imputer with bounds-safe uncertainty quantification, and is still worth publishing.

---

*Phase 2.5 (Socratic revision coaching) is available on request. It walks through which three changes you would make if you could only make three, and how you would answer DA-1.*
