import sys

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/AstrophysicalParameters_000000-003111.csv"
OUT_PATH = "data/cleaned/gaia_stars.csv"

STELLAR_FEATURES = ["st_teff", "st_rad", "st_mass", "st_met_FeH", "st_lum", "st_logg", "st_age"]
GAIA_COLUMNS = {
    "st_teff": "teff_gspphot",
    "st_rad":  "radius_gspphot",
    "st_mass": "mass_flame",
    "st_logg": "logg_msc1",
    "st_age":  "age_flame",
}
FEH_COLUMNS = ("fem_gspspec", "mh_gspspec")
LUM_COLUMN  = "lum_flame"


def gaia_stars(df):
    """Build a table of whole Gaia stars with every stellar parameter observed.

    Direct columns are renamed to catalog names; [Fe/H] is the spectroscopic
    [Fe/M] + [M/H], and luminosity is log10(L / L_sun) to match STELLARHOSTS.

    Args:
        df (pd.DataFrame): Gaia DR3 astrophysical-parameters table.

    Returns:
        pd.DataFrame: (n_complete, 7) float64 table with columns STELLAR_FEATURES.
    """
    stars = df[list(GAIA_COLUMNS.values())].rename(columns={v: k for k, v in GAIA_COLUMNS.items()})
    stars["st_met_FeH"] = df[FEH_COLUMNS[0]] + df[FEH_COLUMNS[1]]
    stars["st_lum"] = np.log10(df[LUM_COLUMN])
    return stars[STELLAR_FEATURES].dropna().astype(np.float64).reset_index(drop=True)


def main(raw_path=RAW_PATH, out_path=OUT_PATH):
    """Write the complete whole-star Gaia table to CSV.

    Args:
        raw_path (str): Raw Gaia CSV.
        out_path (str): Output CSV.

    Returns:
        pd.DataFrame: The saved table.
    """
    columns = [*GAIA_COLUMNS.values(), *FEH_COLUMNS, LUM_COLUMN]
    stars = gaia_stars(pd.read_csv(raw_path, usecols=columns, comment="#", low_memory=False))
    stars.to_csv(out_path, index=False)
    print(f"Saved {len(stars)} complete Gaia stars to {out_path}")
    return stars


if __name__ == "__main__":
    main(*sys.argv[1:])
