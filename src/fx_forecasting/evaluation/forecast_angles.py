"""Dated benchmark blends and scoring diagnostics on matched forecast rows."""

import numpy as np
import pandas as pd

from fx_forecasting.evaluation.adapted_rfe import mature_mask, metrics
from fx_forecasting.evaluation.literature_screen import equal_currency_rmse


def currency_mean_predictions(table, train, scored):
    """Map means from finite training targets to the scored currency rows."""
    targets = table.loc[train, "target"]
    if targets.empty or not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ValueError("Currency means require nonempty, finite training targets")
    means = targets.groupby(level="currency", observed=True).mean()
    currencies = scored.index.get_level_values("currency")
    predictions = means.reindex(currencies).to_numpy(dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("Some scored currencies lack finite training means")
    return predictions


def select_blend(tuning, candidates, baseline, weights):
    """Choose the blend on tuning RMSE, favoring less learned weight, then more L2."""
    if tuning.empty or not np.isfinite(tuning.target.to_numpy(dtype=float)).all():
        raise ValueError("Blend selection requires nonempty, finite tuning targets")
    weights = np.asarray(weights, dtype=float)
    if (weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
            or ((weights < 0) | (weights > 1)).any()):
        raise ValueError("Blend weights must be a nonempty sequence in [0, 1]")
    if not candidates or any(not np.isfinite(penalty) or penalty <= 0 for penalty in candidates):
        raise ValueError("Blend candidates require finite, positive penalties")

    def checked_vector(prediction):
        vector = np.asarray(prediction, dtype=float)
        if vector.shape != (len(tuning),) or not np.isfinite(vector).all():
            raise ValueError("Need one finite prediction per tuning row")
        return vector

    baseline = checked_vector(baseline)
    rows = []
    for penalty, prediction in sorted(candidates.items()):
        candidate = checked_vector(prediction)
        for weight in sorted(weights):
            if weight == 0:
                blended = baseline
            elif weight == 1:
                blended = candidate
            else:
                blended = (1 - weight) * baseline + weight * candidate
            score = equal_currency_rmse(tuning, blended)
            if not np.isfinite(score):
                raise ValueError("Blend tuning RMSE must be finite")
            rows.append((float(weight), float(penalty), score))
    best = min(rows, key=lambda row: (row[2], row[0], -row[1]))
    return best, pd.DataFrame(rows, columns=["weight", "penalty", "tuning_rmse"])


def make_strata(table, fold):
    """Classify scored rows with training quantiles; realized moves are ex post."""
    cutoff = fold["refit_end"]
    train = table.loc[mature_mask(table, cutoff)]
    scored = table.loc[mature_mask(table, fold["evaluation_end"], after=cutoff)]
    if train.empty or scored.empty:
        raise ValueError("Strata require nonempty mature training and evaluation rows")
    currencies = scored.index.get_level_values("currency")
    train_volatility = train.volatility_12m.where(np.isfinite(train.volatility_12m))
    volatility_threshold = train_volatility.groupby(level="currency", observed=True).quantile(.8)
    target_threshold = train.target.abs().groupby(level="currency", observed=True).quantile(.9)
    volatility = scored.volatility_12m.to_numpy(dtype=float)
    volatility_cut = volatility_threshold.reindex(currencies).to_numpy(dtype=float)
    target_cut = target_threshold.reindex(currencies).to_numpy(dtype=float)
    if not np.isfinite(np.stack([volatility, volatility_cut, target_cut])).all():
        raise ValueError("Scored rows require finite origin volatility and training thresholds")
    return pd.DataFrame({
        "fold": fold["fold"],
        "origin": scored.index.get_level_values("period").astype(str),
        "currency": currencies,
        "high_origin_volatility": volatility > volatility_cut,
        "large_realized_move": scored.target.abs().to_numpy() > target_cut,
        "volatility_80_threshold": volatility_cut,
        "abs_target_90_threshold": target_cut,
    })


def analyze_forecasts(predictions, strata, reference="currency_mean"):
    """Score fixed predictions, including ex-post move strata and currency omissions."""
    keys = ["fold", "origin", "currency"]
    model_keys = ["model", *keys]
    _check_keys(predictions, model_keys)
    _check_keys(strata, keys)
    if not np.isfinite(predictions[["actual", "prediction"]].to_numpy(dtype=float)).all():
        raise ValueError("Forecast actuals and predictions must be finite")
    ref_actual = predictions.loc[predictions.model.eq(reference)].set_index(keys).actual.sort_index()
    if ref_actual.empty:
        raise ValueError(f"Missing forecast reference {reference!r}")
    for _, frame in predictions.groupby("model", observed=True):
        actual = frame.set_index(keys).actual.sort_index()
        if not actual.index.equals(ref_actual.index) or not np.array_equal(actual, ref_actual):
            raise ValueError("Forecast models must have identical scored keys and actuals")
    if not strata.set_index(keys).sort_index().index.equals(ref_actual.index):
        raise ValueError("Strata must contain exactly the matched forecast keys")

    aggregate, currency = metrics(predictions, ("model",))
    fold, _ = metrics(predictions)
    aggregate = aggregate.merge(_pooled_diagnostics(predictions), on="model", validate="one_to_one")
    reference_rmse = currency.loc[currency.model.eq(reference)].set_index("currency").rmse
    currency["reference_rmse"] = currency.currency.map(reference_rmse)
    currency["rmse_delta"] = currency.rmse - currency.reference_rmse
    denominator = currency.reference_rmse.where(currency.reference_rmse.gt(0))
    currency["relative_rmse_skill_pct"] = -100 * currency.rmse_delta.div(denominator)

    differences = currency.groupby("model").rmse_delta.transform("sum") - currency.rmse_delta
    remaining = currency.groupby("model").currency.transform("size") - 1
    leave_out = currency[["model", "currency"]].rename(columns={"currency": "omitted_currency"})
    leave_out["rmse_difference_vs_reference"] = differences.div(remaining.where(remaining.gt(0)))

    labels = {"high_origin_volatility": "other_origin_volatility",
              "large_realized_move": "other_realized_move"}
    joined = predictions.merge(strata[[*keys, *labels]], on=keys, validate="many_to_one")
    subsets = []
    for flag, other in labels.items():
        membership = joined[flag]
        if not pd.api.types.is_bool_dtype(membership) or membership.isna().any():
            raise ValueError(f"Stratum {flag!r} requires boolean membership on every scored row")
        by_stratum = joined.assign(stratum=np.where(membership, flag, other))
        summary, _ = metrics(by_stratum, ("stratum", "model"))
        subsets.append(summary)
    return {"aggregate": aggregate, "currency": currency, "fold": fold,
            "strata": pd.concat(subsets, ignore_index=True), "leave_one_currency_out": leave_out}


def _check_keys(frame, keys):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Need unique, complete keys for {', '.join(keys)}")


def _pooled_diagnostics(predictions):
    errors = predictions.actual - predictions.prediction
    pooled = predictions.assign(error=errors, square=errors.pow(2), absolute=errors.abs())
    by_model = pooled.groupby("model", observed=True)
    summary = by_model.agg(pooled_rmse=("square", "mean"), pooled_mae=("absolute", "mean"),
                           mean_bias=("error", "mean"))
    summary["pooled_rmse"] = summary.pooled_rmse.pow(.5)
    sd = by_model[["actual", "prediction"]].std(ddof=0)
    summary["prediction_sd_to_actual_sd"] = sd.prediction.div(sd.actual.where(sd.actual.gt(0)))

    directed = pooled.loc[pooled.actual.abs().gt(1e-12) & pooled.prediction.abs().gt(1e-12)].copy()
    directed["correct"] = directed.actual.gt(0).eq(directed.prediction.gt(0))
    directions = directed.groupby("model", observed=True).correct.agg(
        direction_signals="size", directional_accuracy="mean")
    summary = summary.join(directions)
    summary["direction_signals"] = summary.direction_signals.fillna(0).astype(int)
    by_currency = directed.groupby(["model", "currency"], observed=True).correct.mean()
    summary["equal_currency_directional_accuracy"] = by_currency.groupby(level="model").mean()
    return summary.reset_index()
