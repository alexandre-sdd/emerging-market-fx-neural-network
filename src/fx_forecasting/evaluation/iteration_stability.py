"""Cutoff-specific feature and training perturbations for stability experiments."""

import numpy as np
import pandas as pd

from fx_forecasting.data.arrangements import build_arrangement_features
from fx_forecasting.data.currency_context import compact_correlations, correlation_regime_flags
from fx_forecasting.evaluation.adapted_rfe import Design
from fx_forecasting.models.currency_clustering import _canonical, _fit, _geometry


def fit_return_groups(table, cutoff, *, fit_start="2011-01", k=3, noise_fraction=0., seed=0):
    """Fit adjusted-return groups on the exact common monthly prefix."""
    if not np.isfinite(noise_fraction) or noise_fraction < 0:
        raise ValueError("Return noise fraction must be finite and nonnegative")
    dates = pd.period_range(fit_start, cutoff, freq="M")
    returns = table.fx_change_1m.unstack("currency").sort_index(axis=1).reindex(dates)
    currencies = returns.columns.tolist()
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(currencies):
        raise ValueError("K must be an integer within the currency count")
    if len(returns) < 2 or not np.isfinite(returns.to_numpy(float)).all():
        raise ValueError("Clustering requires complete common monthly returns through the cutoff")
    if noise_fraction:
        shocks = np.random.default_rng(seed).normal(size=returns.shape)
        returns = returns + shocks * (noise_fraction * returns.std(ddof=0)).to_numpy()
    method = "adjusted_average"
    standardized, _, tree = _geometry(returns, method)
    labels, _ = _fit(standardized, method, k, tree, seed)
    return dict(zip(currencies, _canonical(labels, currencies).tolist()))


def replace_correlations(table, pairs, memberships, cutoff, *, window=9, minimum_peers=2,
                         minimum_threshold_months=36):
    """Recompute compact raw correlations and cutoff-fitted flags from cached pairs."""
    currencies = sorted(table.index.get_level_values("currency").unique())
    features, _ = compact_correlations(pairs, currencies, memberships, window=window,
                                       return_view="raw", minimum_peers=minimum_peers)
    flags, thresholds = correlation_regime_flags(features, fit_end=str(pd.Period(cutoff, "M")),
                                                minimum_months=minimum_threshold_months)
    replacement = features.join(flags).reindex(table.index)
    out = table.copy()
    out[replacement.columns] = replacement
    return out, thresholds


def replace_announcements(table, registry, settings, *, delay=1, recent=3):
    """Rebuild public and effective-date encodings for existing announcement columns."""
    dates = table.index.get_level_values("period").unique().sort_values()
    currencies = sorted(table.index.get_level_values("currency").unique())
    panel = build_arrangement_features(
        dates, currencies, registry, settings["arrangement_feature_updates"],
        delay_months=delay, recent_months=recent,
        extra_state_features=tuple(settings.get("additional_arrangement_features", {})),
    )
    columns = table.columns.intersection(panel.values.columns)
    out = table.copy()
    out[columns] = panel.values[columns].reindex(table.index)
    return out


def perturb_training(table, train, features, global_features, continuous_features, *, fraction, seed):
    """Perturb finite continuous training inputs using training-only Design scales."""
    if not np.isfinite(fraction) or fraction < 0:
        raise ValueError("Training noise fraction must be finite and nonnegative")
    out = table.copy()
    continuous = [feature for feature in features if feature in continuous_features]
    if not fraction or not continuous:
        return out
    training = table.loc[train, continuous]
    currencies = sorted(table.index.get_level_values("currency").unique())
    design = Design.fit(table, train, continuous, currencies)
    periods = training.index.get_level_values("period")
    dates = periods.unique().sort_values()
    rng = np.random.default_rng(seed)
    for feature, scale in zip(design.features, design.scale):
        raw = training[feature].to_numpy(dtype=float)
        if feature in global_features:
            shocks = rng.normal(size=len(dates))[dates.get_indexer(periods)]
        else:
            shocks = rng.normal(size=len(training))
        finite = np.isfinite(raw)
        if finite.any():
            if pd.api.types.is_integer_dtype(out[feature]):
                out[feature] = out[feature].astype(float)
            out.loc[training.index[finite], feature] = raw[finite] + fraction * scale * shocks[finite]
    return out
