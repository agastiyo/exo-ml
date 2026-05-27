"""
Dataset loaders and physical bounds for the SWRF-Impute paper.

STELLARHOSTS              - real NASA Exoplanet Archive table; the τ-filtered
                            matrix becomes the input to the §6.3 application.
SYNTHETIC_STELLARHOSTS    - complete-case synthetic population that drives the
                            §6 validation harness (deterministic given a seed).
BOUNDS                    - per-feature physical bounds for SWRF-Impute.
"""
import numpy as np
import pandas as pd


class STELLARHOSTS:
  """Real NASA Exoplanet Archive stellar-host table.

  Loads the cleaned CSV (one row per host, see src/data-scripts/stellarhost_data_clean.py)
  and exposes feature subsetting by missingness threshold τ. The τ-filtered
  matrix is the input to the §6.3 SWRF-imputed PCA pipeline.
  """
  def __init__(self):
    self.df               = pd.read_csv('data/cleaned/STELLARHOSTS.csv', comment='#')
    self.all_features     = self.df.columns.to_list()
    self.percent_missing  = self.df.isna().mean().to_dict()

  def get_missingness(self, col=None):
    if col is not None:
      return self.percent_missing[col]
    return self.percent_missing

  def feature_names(self, tau=0.7):
    """Features with missing fraction ≤ τ. τ=0.50 gives 6 features; τ=0.70 gives 8."""
    return [k for k, v in self.percent_missing.items() if v <= tau]

  def X(self, tau=0.7):
    return self.df[self.feature_names(tau)].to_numpy()


class SYNTHETIC_STELLARHOSTS:
  """Complete-case synthetic stellar-host population.

  Drawn from per-feature empirical distributions from a Gaia DR3 sample
  (see src/data-scripts/gaia_data_clean.py), then linked via the closed-form
  physics relations for st_lum and st_logg so the joint structure is
  determined rather than independent.
  """
  FEATURE_NAMES = ['sy_pnum', 'sy_snum', 'st_teff', 'st_rad', 'st_mass',
                   'st_met_FeH', 'st_lum', 'st_logg', 'st_age']

  def __init__(self, n_stars=500, seed=None):
    self.n_stars       = n_stars
    self.feature_names = list(self.FEATURE_NAMES)
    rng                = np.random.default_rng(seed)
    gaia_dir           = "data/cleaned/gaia_arrays"

    # System counts — Poisson, then clamped so every system has ≥1 planet, with
    # multi-star systems trading planets for stars.
    sy_snum = rng.poisson(0.1, n_stars) + 1
    sy_pnum = rng.poisson(1.5, n_stars) + 1 - (sy_snum - 1)
    sy_pnum = np.maximum(sy_pnum, 1)

    # Stellar parameters — bootstrap from the cleaned Gaia DR3 sample.
    st_teff    = rng.choice(np.load(f"{gaia_dir}/teff.npy"),   n_stars)   # K
    st_rad     = rng.choice(np.load(f"{gaia_dir}/radius.npy"), n_stars)   # R☉
    st_mass    = rng.choice(np.load(f"{gaia_dir}/mass.npy"),   n_stars)   # M☉
    st_age     = rng.choice(np.load(f"{gaia_dir}/age.npy"),    n_stars)   # Gyr
    st_met_FeH = rng.choice(np.load(f"{gaia_dir}/feh.npy"),    n_stars)   # dex
    # Mild planet-count metallicity correlation: |[Fe/H]| inflates by 20% per planet.
    st_met_FeH = st_met_FeH + np.abs(0.2 * sy_pnum * st_met_FeH)

    # Derived from the bootstrapped triplet (teff, rad, mass) via closed-form physics.
    L_SUN_W   = 3.828e26  # solar luminosity in W
    SIGMA_SB  = 5.67e-8   # Stefan-Boltzmann (W m^-2 K^-4)
    R_SUN_M   = 6.96e8    # solar radius in m
    st_lum    = np.log10(4 * np.pi * (st_rad * R_SUN_M) ** 2 * SIGMA_SB * st_teff ** 4 / L_SUN_W)
    st_logg   = np.log10(2.74e4 * (st_mass / st_rad ** 2))   # log10(cm s^-2)

    self.synth_X = np.column_stack([sy_pnum, sy_snum, st_teff, st_rad, st_mass,
                                    st_met_FeH, st_lum, st_logg, st_age])

  def X(self):
    return self.synth_X


class BOUNDS:
  """Per-feature physical bounds for SWRF-Impute (lo, hi); either may be None.

  Sources:
    sy_pnum, sy_snum   — definitional (catalog requires ≥1 of each)
    st_teff/rad/mass   — hydrogen-burning limit (Kumar 1963; Chabrier & Baraffe 1997)
    st_lum             — HBL minimum L ≈ 10^-4 L☉
    st_logg            — HBL ceiling log10(g_⊙·0.072/0.085²) = 5.44
    st_met_FeH         — no physical hard limit
    st_age             — age of the Universe (Planck 2018, 13.787 Gyr)
    st_dens            — definitionally positive (g/cm³); no published hard ceiling at stellar densities
    st_vsin            — non-negative (km/s); no hard upper bound at observed regimes
    st_rotp            — strictly positive (days)
    st_radv            — no physical hard limit (km/s; system-dependent)
    st_met_{MH,NH,mH}  — no physical hard limit (alternate metallicity scales)
  """
  bounds = {
    'sy_pnum'    : (1,    None),
    'sy_snum'    : (1,    None),
    'st_teff'    : (2000, None),
    'st_rad'     : (0.08, None),
    'st_mass'    : (0.08, None),
    'st_met_FeH' : (None, None),
    'st_met_MH'  : (None, None),
    'st_met_NH'  : (None, None),
    'st_met_mH'  : (None, None),
    'st_lum'     : (-4,   None),
    'st_logg'    : (None, 5.44),
    'st_age'     : (0,    13.787),
    'st_dens'    : (0,    None),
    'st_vsin'    : (0,    None),
    'st_rotp'    : (0,    None),
    'st_radv'    : (None, None),
  }

  def get_bounds_list(self, columns):
    """Return [(lo, hi), …] in the same order as `columns`."""
    return [self.bounds[col] for col in columns]
