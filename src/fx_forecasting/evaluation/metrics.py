"""Forecast loss, directional accuracy, and currency-level Clark–West comparisons."""

import math

import numpy as np
import pandas as pd


_MODEL_KEYS = ["model", "horizon", "credit"]
_RANDOM_WALK = "random_walk"
_NESTED_OLS_MODELS = {"ar1", "taylor"}
_REPORTING_GROUPS = {"advanced", "emerging_and_developing"}


def _prediction_frame(predictions: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    model_keys = _MODEL_KEYS + (["seed"] if "seed" in predictions else [])
    observation_keys = [*model_keys, "currency", "origin"]
    columns = [*observation_keys, "actual", "prediction"]
    if missing := set(columns).difference(predictions.columns):
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    data = predictions[columns].copy()
    data["origin"] = pd.PeriodIndex(data.origin, freq="M")
    if data[observation_keys].isna().any().any() or data.duplicated(observation_keys).any():
        raise ValueError("Prediction keys must uniquely identify complete monthly rows")
    if not pd.api.types.is_integer_dtype(data.horizon) or not data.horizon.gt(0).all():
        raise ValueError("Horizon must be a positive integer number of months")
    data = data.astype({"actual": float, "prediction": float})
    if not np.isfinite(data[["actual", "prediction"]].to_numpy()).all():
        raise ValueError("Actuals and predictions must be finite")
    if data.loc[data.model.eq(_RANDOM_WALK), "prediction"].ne(0).any():
        raise ValueError("The no-change random walk must forecast zero return")
    return data, model_keys


def summarize_core(
    predictions: pd.DataFrame, groups: dict[str, str], *, direction_tolerance: float = 1e-12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the all-currency panel, its economic groups, and each currency.

    The no-change error on a row is the actual return. Every comparison to the
    random walk uses the challenger's same observed rows, independent of seed.
    RMSE ratios use observation-pooled errors. Directional accuracy conditions
    on actual and predicted moves above the tolerance in absolute value.
    """
    if not np.isfinite(direction_tolerance) or direction_tolerance < 0:
        raise ValueError("Direction tolerance must be finite and nonnegative")
    data, model_keys = _prediction_frame(predictions)
    currency_group = data.currency.map(groups)
    if not currency_group.isin(_REPORTING_GROUPS).all():
        raise ValueError("Each scored currency needs an advanced or emerging_and_developing group")

    error = data.actual - data.prediction
    near_zero_actual = data.actual.abs().le(direction_tolerance)
    near_zero_prediction = data.prediction.abs().le(direction_tolerance)
    directional = ~(near_zero_actual | near_zero_prediction)
    data = data.assign(
        group=currency_group,
        squared_error=error.pow(2),
        absolute_error=error.abs(),
        rw_squared_error=data.actual.pow(2),
        directional=directional,
        direction_correct=directional & data.actual.gt(0).eq(data.prediction.gt(0)),
        near_zero_actual=near_zero_actual,
        near_zero_prediction=near_zero_prediction,
    )
    currency = data.groupby([*model_keys, "currency", "group"], observed=True).agg(
        n=("actual", "size"),
        mse=("squared_error", "mean"),
        mae=("absolute_error", "mean"),
        rw_mse=("rw_squared_error", "mean"),
        n_directional=("directional", "sum"),
        n_direction_correct=("direction_correct", "sum"),
        n_near_zero_actual=("near_zero_actual", "sum"),
        n_near_zero_prediction=("near_zero_prediction", "sum"),
    ).reset_index()
    currency["rmse"] = np.sqrt(currency.mse)
    currency["rw_rmse"] = np.sqrt(currency.rw_mse)
    currency["rmse_ratio_vs_rw"] = currency.rmse / currency.rw_rmse.where(currency.rw_rmse.gt(0))
    currency["r2_vs_rw_pct"] = 100 * (1 - currency.mse / currency.rw_mse.where(currency.rw_mse.gt(0)))
    currency["direction_accuracy"] = currency.n_direction_correct / currency.n_directional.where(currency.n_directional.gt(0))

    aggregate = pd.concat([currency, currency.assign(group="all")], ignore_index=True)
    aggregate = aggregate.assign(
        squared_error_sum=aggregate.mse * aggregate.n,
        rw_squared_error_sum=aggregate.rw_mse * aggregate.n,
        beats_rw=aggregate.r2_vs_rw_pct.gt(0),
    )
    summary = aggregate.groupby([*model_keys, "group"], observed=True).agg(
        n=("n", "sum"),
        n_currencies=("currency", "size"),
        mean_currency_rmse=("rmse", "mean"),
        mean_currency_mae=("mae", "mean"),
        mean_currency_rmse_ratio_vs_rw=("rmse_ratio_vs_rw", "mean"),
        squared_error_sum=("squared_error_sum", "sum"),
        rw_squared_error_sum=("rw_squared_error_sum", "sum"),
        mean_currency_r2_vs_rw_pct=("r2_vs_rw_pct", "mean"),
        median_currency_r2_vs_rw_pct=("r2_vs_rw_pct", "median"),
        n_currencies_beating_rw=("beats_rw", "sum"),
        n_directional=("n_directional", "sum"),
        n_direction_correct=("n_direction_correct", "sum"),
        n_near_zero_actual=("n_near_zero_actual", "sum"),
        n_near_zero_prediction=("n_near_zero_prediction", "sum"),
    ).reset_index()
    summary["pooled_rmse"] = np.sqrt(summary.pop("squared_error_sum") / summary.n)
    summary["pooled_rw_rmse"] = np.sqrt(summary.pop("rw_squared_error_sum") / summary.n)
    summary["rmse_ratio_vs_rw"] = summary.pooled_rmse / summary.pooled_rw_rmse.where(summary.pooled_rw_rmse.gt(0))
    summary["direction_accuracy"] = summary.n_direction_correct / summary.n_directional.where(summary.n_directional.gt(0))
    return summary, currency


def _calendar_hac(values: np.ndarray, months: np.ndarray, lag: int) -> tuple[float, float, str]:
    """Bartlett HAC standard error of the observed mean using month distances."""
    n = len(values)
    if n < lag + 2:
        return np.nan, np.nan, "insufficient_observations"
    if np.all(values == values[0]):
        return 0.0, np.nan, "zero_variance"

    # Missing calendar months contribute no residual or cross-product.
    mean = values.mean()
    residuals = np.zeros(months[-1] - months[0] + 1)
    residuals[months - months[0]] = values - mean
    score_variance = np.dot(residuals, residuals)
    for distance in range(1, min(lag + 1, len(residuals))):
        weight = 1 - distance / (lag + 1)
        score_variance += 2 * weight * np.dot(residuals[distance:], residuals[:-distance])
    if score_variance <= 0:
        return 0.0, np.nan, "zero_variance"
    standard_error = np.sqrt(score_variance) / n
    return standard_error, mean / standard_error, "ok"


def clark_west_by_currency(
    predictions: pd.DataFrame, *, hac_lag_rule: str | int = "horizon_minus_one",
) -> pd.DataFrame:
    """Report adjusted MSPE and calendar HAC statistics versus no change.

    A fixed nonnegative lag can be supplied for a sensitivity check. The
    one-sided normal tail is a nominal reference for nested OLS comparisons.
    Penalized and neural model comparisons report descriptive statistics.
    """
    if hac_lag_rule != "horizon_minus_one" and (
        not isinstance(hac_lag_rule, (int, np.integer)) or hac_lag_rule < 0
    ):
        raise ValueError("Use horizon_minus_one or a nonnegative fixed HAC lag")
    data, model_keys = _prediction_frame(predictions)
    data = data.loc[data.model.ne(_RANDOM_WALK)].sort_values("origin")
    # With a zero benchmark forecast, e_RW² - e_model² + (f_RW - f_model)² = 2*y*f_model.
    data["adjusted_mspe"] = 2 * data.actual * data.prediction

    keys = [*model_keys, "currency"]
    fields = [
        "n", "cw_adjusted_mspe_mean", "hac_lag", "hac_standard_error", "statistic",
        "one_sided_p_nominal", "inference_scope", "inference_status",
    ]
    rows = []
    for key, group in data.groupby(keys, observed=True):
        result = dict(zip(keys, key))
        model, horizon = result["model"], result["horizon"]
        lag = horizon - 1 if hac_lag_rule == "horizon_minus_one" else int(hac_lag_rule)
        adjusted_mspe = group.adjusted_mspe.to_numpy(dtype=float)
        months = group.origin.array.asi8
        standard_error, statistic, status = _calendar_hac(adjusted_mspe, months, lag)

        scope = "descriptive_only"
        p_value = np.nan
        if model in _NESTED_OLS_MODELS:
            scope = "nested_ols_nominal_normal_reference"
            if model != "ar1":
                scope = "nested_ols_multiple_predictors_nominal_normal_reference"
            if status == "ok":
                p_value = 0.5 * math.erfc(statistic / math.sqrt(2))

        rows.append({
            **result,
            "n": len(group),
            "cw_adjusted_mspe_mean": adjusted_mspe.mean(),
            "hac_lag": lag,
            "hac_standard_error": standard_error,
            "statistic": statistic,
            "one_sided_p_nominal": p_value,
            "inference_scope": scope,
            "inference_status": status,
        })
    return pd.DataFrame(rows, columns=[*keys, *fields])
