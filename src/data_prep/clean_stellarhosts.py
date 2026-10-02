import re
import sys

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/STELLARHOSTS_2026.02.22_11.35.01.csv"
OUT_PATH = "data/cleaned/STELLARHOSTS.csv"

PARAM_COLUMNS = ["st_teff", "st_rad", "st_mass", "st_met", "st_lum", "st_logg", "st_age",
                 "st_dens", "st_vsin", "st_rotp", "st_radv"]
METALLICITY_RATIOS = {"st_met_FeH": "[Fe/H]", "st_met_MH": "[M/H]",
                      "st_met_NH": "[N/H]", "st_met_mH": "[m/H]"}


def _extract_year(refname):
    """Latest four-digit year (1800-2099) in a reference string.

    Args:
        refname (str | float): Reference name, or NaN.

    Returns:
        float: The year, or NaN if none is found.
    """
    if pd.isna(refname):
        return np.nan
    years = re.findall(r"\b(18\d{2}|19\d{2}|20\d{2})\b", str(refname))
    return max(int(y) for y in years) if years else np.nan


def _choose_most_recent(group):
    """Pick one row per host: among the most recent references, the most complete row.

    Rows from the latest reference year are candidates (all rows if no year is
    known); the candidate with the most non-null PARAM_COLUMNS wins, first on ties.

    Args:
        group (pd.DataFrame): All archive rows for one host.

    Returns:
        pd.Series: The chosen row.
    """
    if group["st_ref_year"].notna().any():
        group = group[group["st_ref_year"] == group["st_ref_year"].max()]
    return group.loc[group[PARAM_COLUMNS].notna().sum(axis=1).idxmax()]


def clean_stellarhosts(raw):
    """Reduce the raw archive table to one numeric row per host.

    Metallicity is split into one column per ratio, and non-numeric columns
    are dropped.

    Args:
        raw (pd.DataFrame): Raw NASA Exoplanet Archive STELLARHOSTS table.

    Returns:
        pd.DataFrame: One row per host, numeric columns only.
    """
    raw = raw.assign(st_ref_year=raw["st_refname"].apply(_extract_year))
    rows = [_choose_most_recent(group) for _, group in raw.groupby("hostname", sort=False)]
    df = pd.DataFrame(rows).reset_index(drop=True)

    for column, ratio in METALLICITY_RATIOS.items():
        df[column] = df["st_met"].where(df["st_metratio"] == ratio)
    df = df.drop(columns=["st_met", "st_ref_year"])
    return df.select_dtypes(include=[np.number])


def main(raw_path=RAW_PATH, out_path=OUT_PATH):
    """Clean the raw STELLARHOSTS export and write the result to CSV.

    Args:
        raw_path (str): Raw archive CSV.
        out_path (str): Output CSV.

    Returns:
        pd.DataFrame: The cleaned table.
    """
    df = clean_stellarhosts(pd.read_csv(raw_path, comment="#"))
    df.to_csv(out_path, index=False)
    print(f"Saved {df.shape} to {out_path}")
    return df


if __name__ == "__main__":
    main(*sys.argv[1:])
