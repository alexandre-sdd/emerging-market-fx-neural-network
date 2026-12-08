"""Yearly expanding-window version of the pooled Ridge context screen.

Same inputs, preprocessing (`context_screen._prepare`: training-only median
filling, standardisation, missing indicators, currency dummies) and penalty
grid as `context_screen.run_context_screen`, but refitted every
`refit_every` months from `eval_start`. For a refit month R and horizon h:

    train       origins t with t + h <= R (targets realised by R)
    validation  the last `val_months` training origins; the penalty with the
                lowest equal-currency RMSE is kept
    fit         origins ending h months before validation starts (purge, so
                that overlapping targets do not leak into validation)
    test        origins R ... R + refit_every - 1, forecast by the model
                refitted on all training origins with the chosen penalty

The Ridge penalty is alpha = l2 x number of training rows, as in the screen.
"""

from __future__ import annotations

# Third-party library imports
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

# Local application imports
from fx_forecasting.evaluation.context_screen import _prepare

DEFAULT_L2_GRID = (.001, .01, .1, 1.)

# Number of fits where SVD failed and the Cholesky solver was used instead.
SOLVER_FALLBACKS = {"count": 0}


def fit_ridge(alpha: float, x: np.ndarray, y: np.ndarray) -> Ridge:
    """
    Fit a Ridge regression, by SVD with an exact Cholesky fallback.

    Parameters
    ----------
    alpha : float
        Ridge penalty.
    x : np.ndarray
        Design matrix.
    y : np.ndarray
        Target vector.

    Returns
    -------
    Ridge
        Fitted model. LAPACK's SVD occasionally fails to converge in forked
        worker processes; Cholesky gives the same estimate.
    """
    try:
        return Ridge(alpha=alpha, solver="svd").fit(x, y)
    except np.linalg.LinAlgError:
        SOLVER_FALLBACKS["count"] += 1
        return Ridge(alpha=alpha, solver="cholesky").fit(x, y)


def equal_currency_rmse(errors: np.ndarray, currency: pd.Index) -> float:
    """
    Average across currencies of each currency's RMSE.

    Parameters
    ----------
    errors : np.ndarray
        Forecast errors.
    currency : pd.Index
        Currency of each error.

    Returns
    -------
    float
        Equal-weight mean of the per-currency RMSE.
    """
    return float(pd.Series(errors ** 2, index=currency).groupby(level=0).mean().pow(.5).mean())


@threadpool_limits.wrap(limits=1)
def run_expanding_screen(table: pd.DataFrame, models: dict[str, tuple[str, ...]], horizon: int, *,
                         eval_start: str = "2010-01", refit_every: int = 12, val_months: int = 36,
                         l2_grid: tuple[float, ...] = DEFAULT_L2_GRID) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Expanding-window pooled Ridge forecasts for several input sets.

    Parameters
    ----------
    table : pd.DataFrame
        Output of `context_screen.make_context_screen_table`, indexed by
        (period, currency), with ``target`` and ``eligible_input`` columns.
    models : dict[str, tuple[str, ...]]
        Model name -> input columns. Models are fitted independently, so
        adding a model never changes another model's forecasts.
    horizon : int
        Forecast horizon in months.
    eval_start : str
        First refit and first test origin ("YYYY-MM").
    refit_every : int
        Months between refits.
    val_months : int
        Validation origins used to choose the penalty.
    l2_grid : tuple[float, ...]
        Candidate penalties (per training row).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Forecasts (origin, currency, model, actual, prediction, refit) and
        coefficients (model, refit, l2, feature, coef) of the numeric
        inputs on the standardised training scale.
    """
    data = table.loc[table.eligible_input & np.isfinite(table.target)].sort_index()
    periods = data.index.get_level_values("period")
    currency = data.index.get_level_values("currency")
    y = data.target.to_numpy(float)
    last = periods.max()
    forecasts, coefs = [], []
    refit = pd.Period(eval_start, "M")
    while refit <= last:
        train_end = refit - horizon
        val_start = train_end - (val_months - 1)
        fit_end = val_start - horizon
        train = np.asarray(periods <= train_end)
        fit = np.asarray(periods <= fit_end)
        val = np.asarray((periods >= val_start) & (periods <= train_end))
        test = np.asarray((periods >= refit) & (periods <= refit + (refit_every - 1)))
        if test.any():
            for name, features in models.items():
                x_fit, _ = _prepare(data, fit, features)
                scores = []
                for l2 in l2_grid:
                    candidate = fit_ridge(float(l2) * int(fit.sum()), x_fit[fit], y[fit])
                    scores.append((equal_currency_rmse(candidate.predict(x_fit[val]) - y[val], currency[val]), l2))
                l2 = min(scores)[1]
                x, _ = _prepare(data, train, features)
                model = fit_ridge(float(l2) * int(train.sum()), x[train], y[train])
                forecasts.append(pd.DataFrame({
                    "origin": periods[test], "currency": currency[test], "model": name,
                    "actual": y[test], "prediction": model.predict(x[test]), "refit": str(refit)}))
                coefs.append(pd.DataFrame({"model": name, "refit": str(refit), "l2": l2,
                                           "feature": list(features), "coef": model.coef_[:len(features)]}))
        refit = refit + refit_every
    return pd.concat(forecasts, ignore_index=True), pd.concat(coefs, ignore_index=True)
