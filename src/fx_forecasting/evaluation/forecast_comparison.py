"""Out-of-sample comparison of a larger forecast model with a nested baseline.

All scores are computed on currency-month forecast rows (origin, currency,
actual, one prediction column per model):

- R2 against the random walk: 1 - sum (y - f)^2 / sum y^2. The driftless
  random walk forecasts no change, so its squared error is y^2.
- Gain in percentage points: R2(model) - R2(baseline)
  = 100 (SSE_baseline - SSE_model) / sum y^2.
- Clark-West test (one-sided, the larger model nests the baseline): the
  adjusted loss differential is averaged across currencies for each origin
  month, and its mean is tested with a Newey-West variance (Bartlett weights,
  `horizon` lags, because h-month targets overlap).
- Holm step-down correction when several blocks are tested together.

References:
    Clark, T. and West, K. (2007). Approximately normal tests for equal
    predictive accuracy in nested models. Journal of Econometrics, 138(1).
    Newey, W. and West, K. (1987). A simple, positive semi-definite,
    heteroskedasticity and autocorrelation consistent covariance matrix.
    Econometrica, 55(3).
    Holm, S. (1979). A simple sequentially rejective multiple test
    procedure. Scandinavian Journal of Statistics, 6(2).
"""

from __future__ import annotations

# Standard library imports
from collections.abc import Iterable

# Third-party library imports
import numpy as np
import pandas as pd
from scipy import stats


def forecasts_to_wide(forecasts: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (origin, currency) with one prediction column per model.

    Parameters
    ----------
    forecasts : pd.DataFrame
        Long forecasts with columns origin, currency, model, actual, prediction.

    Returns
    -------
    pd.DataFrame
        Columns origin, currency, actual and one column per model name.
    """
    return forecasts.pivot_table(index=["origin", "currency", "actual"], columns="model",
                                 values="prediction").reset_index().rename_axis(columns=None)


def select_rows(wide: pd.DataFrame, *, exclude: Iterable[str] = (), first: str | None = None,
                last: str | None = None) -> pd.DataFrame:
    """
    Keep the forecast rows of a currency sample and an origin window.

    Parameters
    ----------
    wide : pd.DataFrame
        Output of `forecasts_to_wide`.
    exclude : Iterable[str]
        Currencies to drop (e.g. the high-inflation currencies).
    first, last : str | None
        Inclusive first and last origin month ("YYYY-MM"); None keeps all.

    Returns
    -------
    pd.DataFrame
        Selected rows.
    """
    origins = pd.PeriodIndex(wide["origin"], freq="M")
    keep = ~wide["currency"].isin(set(exclude))
    if first is not None:
        keep &= origins >= pd.Period(first, "M")
    if last is not None:
        keep &= origins <= pd.Period(last, "M")
    return wide[np.asarray(keep)]


def newey_west_variance(series: np.ndarray, lags: int) -> float:
    """
    Newey-West long-run variance of a time series (Bartlett weights).

    Parameters
    ----------
    series : np.ndarray
        One value per period, in time order.
    lags : int
        Number of autocovariance lags.

    Returns
    -------
    float
        Long-run variance of the series (not of its mean).
    """
    centred = series - series.mean()
    n = len(centred)
    variance = centred @ centred / n
    for k in range(1, lags + 1):
        variance += 2 * (1 - k / (lags + 1)) * (centred[k:] @ centred[:-k]) / n
    return float(variance)


def clark_west_pvalue(actual: pd.Series, baseline: pd.Series, model: pd.Series, origin: pd.Series,
                      horizon: int) -> float:
    """
    One-sided Clark-West p-value that the larger model beats its nested baseline.

    Parameters
    ----------
    actual, baseline, model : pd.Series
        Realised target and the two forecasts, aligned row by row.
    origin : pd.Series
        Forecast origin month of each row; rows are averaged per origin.
    horizon : int
        Forecast horizon in months (Newey-West lags).

    Returns
    -------
    float
        p-value of the null "the extra inputs do not improve the forecast".
    """
    adjusted = (actual - baseline) ** 2 - ((actual - model) ** 2 - (baseline - model) ** 2)
    by_origin = adjusted.groupby(origin).mean().sort_index().to_numpy()
    t_stat = by_origin.mean() / np.sqrt(newey_west_variance(by_origin, horizon) / len(by_origin))
    return float(1 - stats.norm.cdf(t_stat))


def compare_models(wide: pd.DataFrame, model: str, baseline: str, horizon: int, *,
                   exclude: Iterable[str] = (), first: str | None = None, last: str | None = None) -> dict:
    """
    Score a model against its nested baseline on the same forecast rows.

    Parameters
    ----------
    wide : pd.DataFrame
        Output of `forecasts_to_wide`, containing both model columns.
    model, baseline : str
        Column names of the larger model and of the baseline.
    horizon : int
        Forecast horizon in months.
    exclude, first, last
        Row selection, see `select_rows`.

    Returns
    -------
    dict
        months, currencies, baseline_r2 (%), model_r2 (%), gain_pp,
        cw_p (one-sided Clark-West) and currencies_improved (currencies
        whose mean squared error falls).
    """
    rows = select_rows(wide, exclude=exclude, first=first, last=last)
    error_base = (rows["actual"] - rows[baseline]) ** 2
    error_model = (rows["actual"] - rows[model]) ** 2
    denominator = (rows["actual"] ** 2).sum()
    by_currency = (error_base - error_model).groupby(rows["currency"]).mean()
    return {
        "months": int(rows["origin"].nunique()),
        "currencies": int(rows["currency"].nunique()),
        "baseline_r2": 100 * (1 - error_base.sum() / denominator),
        "model_r2": 100 * (1 - error_model.sum() / denominator),
        "gain_pp": 100 * (error_base.sum() - error_model.sum()) / denominator,
        "cw_p": clark_west_pvalue(rows["actual"], rows[baseline], rows[model], rows["origin"], horizon),
        "currencies_improved": int((by_currency > 0).sum()),
    }


def gain_by_group(wide: pd.DataFrame, model: str, baseline: str, groups: pd.Series) -> pd.Series:
    """
    Contribution of each group of rows to the total gain.

    Parameters
    ----------
    wide : pd.DataFrame
        Selected forecast rows.
    model, baseline : str
        Model columns.
    groups : pd.Series
        Group label of each row (e.g. calendar year of the origin).

    Returns
    -------
    pd.Series
        Gain in percentage points per group; the groups sum to the total gain.
    """
    saved = (wide["actual"] - wide[baseline]) ** 2 - (wide["actual"] - wide[model]) ** 2
    return 100 * saved.groupby(groups).sum() / (wide["actual"] ** 2).sum()


def holm_adjust(pvalues: Iterable[float]) -> np.ndarray:
    """
    Holm step-down adjusted p-values.

    Parameters
    ----------
    pvalues : Iterable[float]
        Raw p-values of the tests in one family.

    Returns
    -------
    np.ndarray
        Adjusted p-values in the input order, capped at 1.
    """
    raw = np.asarray(list(pvalues), dtype=float)
    order = np.argsort(raw)
    adjusted = np.empty(len(raw))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(raw) - rank) * raw[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def placebo_pvalue(real_gain: float, placebo_gains: Iterable[float]) -> float:
    """
    Share of placebo draws with a gain at least as large as the real one.

    Parameters
    ----------
    real_gain : float
        Gain of the real inputs.
    placebo_gains : Iterable[float]
        Gains of the placebo inputs.

    Returns
    -------
    float
        (1 + #{placebo >= real}) / (1 + #draws).
    """
    draws = np.asarray(list(placebo_gains), dtype=float)
    return float((1 + (draws >= real_gain).sum()) / (1 + len(draws)))
