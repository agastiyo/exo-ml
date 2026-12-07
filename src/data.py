import numpy as np
import pandas as pd

GAIA_STARS_CSV   = "data/cleaned/gaia_stars.csv"
STELLARHOSTS_CSV = "data/cleaned/STELLARHOSTS.csv"

FEATURE_NAMES = ["sy_pnum", "sy_snum", "st_teff", "st_rad", "st_mass",
                 "st_met_FeH", "st_lum", "st_logg", "st_age"]

PHYSICAL_BOUNDS = {
    "sy_pnum"    : (1,    None),
    "sy_snum"    : (1,    None),
    "st_teff"    : (2000, None),
    "st_rad"     : (0.08, None),
    "st_mass"    : (0.08, None),
    "st_met_FeH" : (None, None),
    "st_lum"     : (-4,   None),
    "st_logg"    : (None, 5.44),
    "st_age"     : (0,    13.787),
    # Extra STELLARHOSTS columns that enter the real-catalog analyses at high τ
    # (Papers B and C); none is in the synthetic population.
    "st_met_MH"  : (None, None),   # alternate metallicity scales: no hard limit
    "st_met_NH"  : (None, None),
    "st_met_mH"  : (None, None),
    "st_dens"    : (0,    None),   # g/cm³, definitionally positive
    "st_vsin"    : (0,    None),   # km/s, non-negative
    "st_rotp"    : (0,    None),   # days, strictly positive
    "st_radv"    : (None, None),   # km/s, system-dependent
}


class STELLARHOSTS:
    """Cleaned NASA Exoplanet Archive STELLARHOSTS table (one row per host).

    Produced by src/data_prep/clean_stellarhosts.py. Exposes feature subsetting
    by missingness threshold τ for the real-catalog analyses.
    """

    def __init__(self):
        self.df              = pd.read_csv(STELLARHOSTS_CSV, comment="#")
        self.all_features    = self.df.columns.to_list()
        self.percent_missing = self.df.isna().mean().to_dict()

    def get_missingness(self, col=None):
        """Missing fraction of one column, or a dict of all columns."""
        if col is not None:
            return self.percent_missing[col]
        return self.percent_missing

    def feature_names(self, tau=0.7):
        """Features with missing fraction ≤ τ. τ=0.50 gives 6 features; τ=0.70 gives 8."""
        return [k for k, v in self.percent_missing.items() if v <= tau]

    def X(self, tau=0.7):
        """(N, P) matrix of the τ-included features, NaN where missing."""
        return self.df[self.feature_names(tau)].to_numpy()


def make_synthetic_population(n_stars=500, seed=42):
    """Build the complete-case synthetic stellar-host population.

    Stellar parameters are whole Gaia DR3 stars drawn without replacement, so
    their joint scatter is real and nothing is derived by formula. System
    counts are Poisson draws (at least one planet and one star, with extra
    stars replacing planets), and [Fe/H] magnitude grows 20% per planet.

    Args:
        n_stars (int): Number of synthetic systems N; at most the Gaia pool size.
        seed (int): Seed for the population generator.

    Returns:
        tuple[np.ndarray, list[str]]: (N, P) complete data matrix and the P
            feature names in column order.
    """
    rng = np.random.default_rng(seed)

    sy_snum = rng.poisson(0.1, n_stars) + 1
    sy_pnum = np.maximum(rng.poisson(1.5, n_stars) + 1 - (sy_snum - 1), 1)

    pool = pd.read_csv(GAIA_STARS_CSV)
    assert n_stars <= len(pool), f"n_stars={n_stars} exceeds the {len(pool)} complete Gaia stars"
    stars = pool.iloc[rng.choice(len(pool), n_stars, replace=False)].reset_index(drop=True)
    stars["st_met_FeH"] += np.abs(0.2 * sy_pnum * stars["st_met_FeH"])
    stars["sy_pnum"], stars["sy_snum"] = sy_pnum, sy_snum

    X = stars[FEATURE_NAMES].to_numpy(dtype=np.float64)
    for p, (lo, hi) in enumerate(get_bounds(FEATURE_NAMES)):
        assert (lo is None or X[:, p].min() >= lo) and (hi is None or X[:, p].max() <= hi), \
            f"{FEATURE_NAMES[p]} outside physical bounds ({lo}, {hi})"
    return X, list(FEATURE_NAMES)


def get_bounds(feature_names):
    """Look up physical bounds for each feature.

    Count bounds are definitional; T_eff, radius, mass, luminosity and log g
    bounds come from the hydrogen-burning limit (Kumar 1963; Chabrier &
    Baraffe 1997); the age ceiling is the age of the Universe (Planck 2020).

    Args:
        feature_names (list[str]): P feature names.

    Returns:
        list[tuple]: P (lo, hi) bounds; either element may be None.
    """
    return [PHYSICAL_BOUNDS[name] for name in feature_names]


def catalog_missing_rates(feature_names):
    """Per-feature missing fraction in the cleaned NASA STELLARHOSTS catalog.

    Used as the RSHM baseline so synthetic masks match the real catalog's
    column-wise missingness.

    Args:
        feature_names (list[str]): P feature names.

    Returns:
        np.ndarray: (P,) missing fraction per feature.
    """
    rates = pd.read_csv(STELLARHOSTS_CSV, comment="#").isna().mean()
    baseline = np.array([rates.get(name, 0.0) for name in feature_names])
    for name in ("sy_pnum", "sy_snum"):
        assert baseline[feature_names.index(name)] == 0.0, f"{name} must be fully observed"
    return baseline
