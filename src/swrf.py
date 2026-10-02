import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import truncnorm


def SWRF_Impute(X, bounds_list,
                n_iters=10, burn_in=10, draws_per_iter=3,
                n_trees=30, max_depth=10,
                weight_str=1, stochastic_str=1, rng=None):
    """Stochastic Weighted Random Forest imputation (single Gibbs-style chain).

    Trains one random forest per feature on the current completed matrix and
    draws each missing cell from a normal truncated to the feature's physical
    bounds, centred on the forest mean with width equal to the across-tree std.
    Forest training rows are weighted by the fraction of their predictors that
    were originally observed, so heavily imputed rows have less influence.

    Args:
        X (np.ndarray): (N, P) data matrix with NaNs at missing cells.
        bounds_list (list[tuple]): P (lo, hi) bounds; either element may be None.
        n_iters (int): Gibbs iterations (forest refits).
        burn_in (int): Snapshots discarded from the start of the output.
        draws_per_iter (int): Snapshots drawn from each set of fitted forests.
        n_trees (int): Trees per forest.
        max_depth (int): Maximum tree depth.
        weight_str (float): Exponent on the row-completeness weights.
        stochastic_str (float): Scale factor on the per-cell draw width.
        rng (np.random.Generator): Random generator; a fresh one if None.

    Returns:
        np.ndarray: (n_iters * draws_per_iter - burn_in, N, P) post-burn-in
            completed matrices.
    """
    assert len(bounds_list) == X.shape[1]
    rng = rng or np.random.default_rng()

    X            = X.copy()
    num_features = X.shape[1]
    is_imputed   = np.isnan(X)

    # Per-feature initialization: uniform-on-bounds where both endpoints are
    # finite. If one endpoint is defined, set the undefined endpoint to the same
    # distance from the mean of observed values, opposite the defined endpoint.
    # Otherwise, fill with the mean of observed values.
    for p in range(num_features):
        nan_rows = is_imputed[:, p]
        if not nan_rows.any():
            continue
        lo, hi = bounds_list[p]
        obs = X[~nan_rows, p]
        mean = float(np.mean(obs))
        std = float(np.std(obs))
        assert not (lo is not None and hi is not None and lo >= hi), f"Invalid bounds for feature {p}: {bounds_list[p]}. Lo cannot be greater than or equal to hi if both are defined."
        assert not (lo is not None and mean < lo), f"Mean of observed values for feature {p} is less than the lower bound: mean={mean}, lo={lo}."
        assert not (hi is not None and mean > hi), f"Mean of observed values for feature {p} is greater than the upper bound: mean={mean}, hi={hi}."
        if lo is not None and hi is not None:
            X[nan_rows, p] = rng.uniform(lo, hi, nan_rows.sum())
        else:
            if len(obs) == 0:
                raise ValueError(f"Feature {p} has no observed values — imputation is undefined.")
            if lo is not None:
                X[nan_rows, p] = rng.uniform(lo, mean+(mean-lo), nan_rows.sum())
            elif hi is not None:
                X[nan_rows, p] = rng.uniform(mean-(hi-mean), hi, nan_rows.sum())
            elif lo is None and hi is None:
                X[nan_rows, p] = rng.normal(mean, std if std > 0 else 1, nan_rows.sum())

    # Per-feature index sets (constant across iterations).
    missing_rows   = [np.where( is_imputed[:, p])[0] for p in range(num_features)]
    observed_rows  = [np.where(~is_imputed[:, p])[0] for p in range(num_features)]
    predictor_cols = [np.delete(np.arange(num_features), p) for p in range(num_features)]

    # One forest per feature; reproducible bootstraps via per-forest seeds.
    forests = [RandomForestRegressor(n_estimators=n_trees, max_depth=max_depth, n_jobs=-1,
                                     random_state=int(rng.integers(0, 2**31)))
               for _ in range(num_features)]

    output = []
    for _ in range(n_iters):
        # Train every forest on the current X.
        for p in range(num_features):
            if len(missing_rows[p]) == 0:
                continue
            op, negp = observed_rows[p], predictor_cols[p]

            # Row weight = fraction of predictor cells that are originally observed,
            # raised to weight_str. Clipped to (1e-6, 1] so no row gets zero weight.
            obs_frac     = (~is_imputed[op][:, negp]).sum(axis=1) / len(negp)
            row_weights  = np.clip(obs_frac ** weight_str, 1e-6, 1)

            forests[p].fit(X[op][:, negp], X[op, p], sample_weight=row_weights)

        # Generate draws_per_iter imputed snapshots from the trained forests.
        for _draw in range(draws_per_iter):
            for p in range(num_features):
                mp = missing_rows[p]
                if len(mp) == 0:
                    continue
                negp     = predictor_cols[p]
                rf       = forests[p]
                X_mpnegp = X[mp][:, negp]

                # Per-tree predictions: (n_trees, n_missing). Mean is the forest
                # prediction; std across trees is the heteroskedastic sigma.
                tree_preds = np.stack([tree.predict(X_mpnegp) for tree in rf.estimators_], axis=0)
                mu_p       = tree_preds.mean(axis=0)
                sigma_p    = np.maximum(tree_preds.std(axis=0) * stochastic_str, 1e-6)

                lo, hi = bounds_list[p]
                a = (lo - mu_p) / sigma_p if lo is not None else np.full(len(mu_p), -np.inf)
                b = (hi - mu_p) / sigma_p if hi is not None else np.full(len(mu_p), +np.inf)
                X[mp, p] = truncnorm.rvs(a, b, loc=mu_p, scale=sigma_p, random_state=rng)

            output.append(X.copy())

    return np.array(output[burn_in:])
