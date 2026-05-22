import pandas as pd
import numpy as np

class STELLARHOSTS:
  '''Class for loading the STELLARHOSTS dataset and creating the data matrix X and initializer matrix X_init.'''
  def __init__(self):

    self.df = pd.read_csv('data/cleaned/STELLARHOSTS.csv', comment='#')
    self.all_features = self.df.columns.to_list()

    self.percent_missing = self.df.isna().mean().to_dict()

    gaia_dir = "data/cleaned/gaia_arrays"
    self.init_dict = {
      'sy_pnum'    : self.df['sy_pnum'].to_numpy(), # Sample from itself
      'sy_snum'    : self.df['sy_snum'].to_numpy(), # Sample from itself
      'st_teff'    : np.load(f"{gaia_dir}/teff.npy"),
      'st_rad'     : np.load(f"{gaia_dir}/radius.npy"),
      'st_mass'    : np.load(f"{gaia_dir}/mass.npy"),
      'st_met_FeH' : np.load(f"{gaia_dir}/feh.npy"),
      'st_met_MH'  : self.df['st_met_MH'].to_numpy(), # No corresponding gaia feature, sample from itself
      'st_met_NH'  : self.df['st_met_NH'].to_numpy(), # No gaia feature
      'st_met_mH'  : self.df['st_met_mH'].to_numpy(), # No gaia feature
      'st_lum'     : np.load(f"{gaia_dir}/lum.npy"),
      'st_logg'    : np.load(f"{gaia_dir}/logg.npy"),
      'st_age'     : np.load(f"{gaia_dir}/age.npy"),
      'st_dens'    : self.df['st_dens'].to_numpy(), # No gaia feature
      'st_vsin'    : np.load(f"{gaia_dir}/vsini.npy"),
      'st_rotp'    : self.df['st_rotp'].to_numpy(), # No gaia feature
      'st_radv'    : self.df['st_radv'].to_numpy() # No gaia feature
    }
  
  def get_missingness(self, col=None):
    '''Returns the missingness of the given column, or all columns if no column is specified.'''
    if col is not None:
      return self.percent_missing[col]
    return self.percent_missing

  def get_init_dist(self, col=None):
    '''Returns the initial distribution of the given column, or all columns if no column is specified.'''
    if col is not None:
      return self.init_dict[col]
    return self.init_dict

  def feature_names(self, tau=0.7):
    '''Returns the list of feature names with missing fraction less than the given threshold.'''
    return [k for k, v in self.percent_missing.items() if v <= tau]

  def X(self, tau=0.7):
    '''Creates the data matrix X using only features with missing fraction below tau.'''
    inc_features = self.feature_names(tau)
    return self.df[inc_features].to_numpy()

  def X_init(self, tau=0.7):
    '''Creates the initializer matrix X_init for features with missing fraction below tau.

    Rows correspond to features; columns are padded with NaN to a uniform length.
    The matrix is transposed so shape is (max_samples, n_features).
    '''
    inc_features = self.feature_names(tau)
    rows = [self.init_dict[f] for f in inc_features]

    max_len = max(r.size for r in rows)
    X_init = np.full((len(rows), max_len), np.nan, dtype=float)
    for i, r in enumerate(rows):
      X_init[i, :r.size] = r

    return X_init.T


class SYNTHETIC_STELLARHOSTS:
  '''Synthetic stellar host dataset with the same features as STELLARHOSTS but no missing values.'''
  def __init__(self, n_stars=500, seed=None):
    self.n_stars = n_stars
    self.rng = np.random.default_rng(seed)

    self.feature_names = ['sy_pnum', 'sy_snum', 'st_teff', 'st_rad', 'st_mass',
                          'st_met_FeH', 'st_lum', 'st_logg', 'st_age']
    gaia_dir = "data/cleaned/gaia_arrays"

    sy_pnum = self.rng.poisson(1.5, n_stars) + 1 # Poisson distribution (can't have zero planets)
    sy_snum = self.rng.poisson(0.1, n_stars) + 1 # Poisson distribution (cant have zero stars in the system)
    sy_pnum = sy_pnum - (sy_snum-1) # Reduce planets if many stars in the system
    sy_pnum = np.array([1 if i<1 else i for i in sy_pnum]) # Make sure all stars have at least 1 planet
    
    st_teff = self.rng.choice(np.load(f"{gaia_dir}/teff.npy"), n_stars) # Temperatures drawn from Gaia in kelvin
    st_rad =  self.rng.choice(np.load(f"{gaia_dir}/radius.npy"), n_stars) # Radius drawn from Gaia in solar radii
    st_mass = self.rng.choice(np.load(f"{gaia_dir}/mass.npy"), n_stars) # Mass drawn from Gaia in solar masses
    st_met_FeH = self.rng.choice(np.load(f"{gaia_dir}/feh.npy"), n_stars) # Metallicity drawn from Gaia in dex
    st_met_FeH = st_met_FeH + np.abs(0.2*sy_pnum*st_met_FeH) # Increase by 20% of its absolute value for each planet

    L_sun = 3.828e26  # solar luminosity in watts
    st_lum = np.log10(4*np.pi*((st_rad*696000000)**2)*(5.67e-8)*(st_teff**4) / L_sun)  # log10(L/L_sun), matching STELLARHOSTS st_lum units
    st_logg = np.log10(2.74e4 * (st_mass / (st_rad**2))) # log surface gravity calculated in log_10(cm/s^2)
    st_age = self.rng.choice(np.load(f"{gaia_dir}/age.npy"), n_stars) # Age drawn from Gaia in Gyr

    self.synth_X = np.array([sy_pnum, sy_snum, st_teff, st_rad, st_mass,
                              st_met_FeH, st_lum, st_logg, st_age]).T

  def X(self):
    '''Returns the synthetic data matrix X.'''
    return self.synth_X


class BOUNDS:
  '''Physical bounds for stellar host features. Used to constrain imputed values.'''
  def __init__(self):
    self.bounds = {
      'sy_pnum'    : (1,    None),   # definitional: catalog requires >=1 confirmed planet
      'sy_snum'    : (1,    None),   # definitional: must have >=1 star
      'st_teff'    : (2000, None),   # hydrogen burning limit minimum Teff
      'st_rad'     : (0.08, None),   # hydrogen burning limit minimum radius
      'st_mass'    : (0.08, None),   # hydrogen burning limit minimum mass
      'st_met_FeH' : (None, None),   # no physical hard limit
      'st_lum'     : (-4,   None),   # HBL minimum luminosity ~10^-4 L_sun
      'st_logg'    : (None, 5.44),   # HBL ceiling: log10(g_sun*0.072/0.085^2)=5.44; no valid lower bound
      'st_age'     : (0,    13.787), # age of universe (Planck 2018)
    }

  def get_bounds_list(self, columns):
    '''Returns a list of (lo, hi) tuples in the same order as `columns`.'''
    return [self.bounds[col] for col in columns]