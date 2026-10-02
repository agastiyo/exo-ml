import os
import sys

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/AstrophysicalParameters_000000-003111.csv"
OUT_DIR  = "data/cleaned/gaia_arrays"

GAIA_COLUMNS = {
    "teff":   "teff_gspphot",
    "radius": "radius_gspphot",
    "mass":   "mass_flame",
    "logg":   "logg_msc1",
    "age":    "age_flame",
    "vsini":  "vsini_esphs",
}
FEH_COLUMNS = ("fem_gspspec", "mh_gspspec")
LUM_COLUMN  = "lum_flame"


def gaia_arrays(df):
    """Extract one non-null float32 array per stellar parameter from the Gaia table.

    Direct columns are copied; [Fe/H] is [Fe/M] + [M/H], and luminosity is
    converted to log10(L / L_sun) to match STELLARHOSTS.

    Args:
        df (pd.DataFrame): Gaia DR3 astrophysical-parameters table.

    Returns:
        dict[str, np.ndarray]: Array name to (n_valid,) float32 values.
    """
    arrays = {"feh": (df[FEH_COLUMNS[0]] + df[FEH_COLUMNS[1]]).dropna().to_numpy(),
              "lum": np.log10(df[LUM_COLUMN].dropna().to_numpy())}
    arrays.update({name: df[column].dropna().to_numpy() for name, column in GAIA_COLUMNS.items()})
    return {name: values.astype(np.float32) for name, values in arrays.items()}


def main(raw_path=RAW_PATH, out_dir=OUT_DIR):
    """Write each Gaia parameter array to <out_dir>/<name>.npy.

    Args:
        raw_path (str): Raw Gaia CSV.
        out_dir (str): Output directory.

    Returns:
        dict[str, np.ndarray]: The saved arrays.
    """
    columns = [*GAIA_COLUMNS.values(), *FEH_COLUMNS, LUM_COLUMN]
    arrays = gaia_arrays(pd.read_csv(raw_path, usecols=columns, comment="#", low_memory=False))
    os.makedirs(out_dir, exist_ok=True)
    for name, values in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), values)
    print(f"Saved {len(arrays)} Gaia arrays to {out_dir}")
    return arrays


if __name__ == "__main__":
    main(*sys.argv[1:])
