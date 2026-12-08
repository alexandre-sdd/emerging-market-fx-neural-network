"""Small, explicit interaction experiment using the existing dated panel."""

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from threadpoolctl import threadpool_limits

from fx_forecasting.evaluation.adapted_rfe import Design


def add_stress_interactions(table, *, minimum_currencies=20):
    """Current-month median absolute return; never use later coverage or values."""
    if table.index.names != ["period", "currency"] or not table.index.is_unique:
        raise ValueError("Need unique (period, currency) rows")
    if not isinstance(minimum_currencies, int) or minimum_currencies < 2:
        raise ValueError("Need at least two observed currencies")
    result = table.copy()
    values = result.fx_change_1m.where(np.isfinite(result.fx_change_1m)).abs()
    monthly = values.groupby(level="period").agg(["median", "count"])
    proxy = monthly["median"].where(monthly["count"] >= minimum_currencies)
    result["global_fx_stress_proxy"] = proxy.reindex(result.index.get_level_values("period")).to_numpy()
    for feature in ("rate_diff", "inflation_diff"):
        result[f"{feature}_x_global_fx_stress"] = result[feature]*result.global_fx_stress_proxy
    return result


@dataclass
class LinearFit:
    design: Design
    estimator: object

    def predict(self, table):
        return self.estimator.predict(self.design.transform(table))


@threadpool_limits.wrap(limits=1)
def fit_linear(table, train, features, *, family, penalty, l1_ratio=.5,
               max_iter=20000, tol=1e-6):
    train = np.asarray(train, dtype=bool)
    if train.sum() < 100 or not np.isfinite(table.loc[train, "target"]).all():
        raise ValueError("Need at least 100 finite, mature training targets")
    currencies = tuple(sorted(table.index.get_level_values("currency").unique()))
    design = Design.fit(table, train, features, currencies)
    x = design.transform(table.loc[train])
    y = table.loc[train, "target"].to_numpy(float)
    if penalty <= 0 or not np.isfinite(penalty):
        raise ValueError("Penalty must be positive")
    if family == "ridge":
        estimator = Ridge(alpha=float(penalty)*int(train.sum()), solver="svd")
    elif family == "elastic_net":
        estimator = ElasticNet(alpha=float(penalty), l1_ratio=float(l1_ratio),
                               max_iter=max_iter, tol=tol, selection="cyclic", random_state=42)
    else:
        raise ValueError("Unknown estimator family")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(x, y)
    return LinearFit(design, estimator)


def equal_currency_rmse(table, prediction):
    prediction = np.asarray(prediction)
    if prediction.shape != (len(table),) or not np.isfinite(prediction).all():
        raise ValueError("Need one finite prediction per scored row")
    square = pd.Series((table.target.to_numpy()-prediction)**2,
                       index=table.index.get_level_values("currency"))
    return float(square.groupby(level=0).mean().pow(.5).mean())
