"""Past-fitted, mask-aware recursive selection and matched Ridge evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


@dataclass
class Design:
    features: tuple[str, ...]
    currencies: tuple[str, ...]
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, table, train, features, currencies):
        raw = table.loc[train, list(features)].to_numpy(float)
        if not len(raw):
            raise ValueError("Empty training sample")
        observed = np.isfinite(raw)
        median = np.array([np.median(raw[observed[:, j], j]) if observed[:, j].any() else 0.
                           for j in range(raw.shape[1])])
        filled = np.where(observed, raw, median)
        scale = filled.std(axis=0)
        return cls(tuple(features), tuple(currencies), median, filled.mean(axis=0),
                   np.where(scale > 1e-12, scale, 1.))

    def transform(self, table):
        raw = table[list(self.features)].to_numpy(float)
        observed = np.isfinite(raw)
        values = (np.where(observed, raw, self.median)-self.mean)/self.scale
        currency = table.index.get_level_values("currency").to_numpy()
        if set(currency)-set(self.currencies):
            raise ValueError("Unknown currency channel")
        identity = (currency[:, None] == np.array(self.currencies)[None, :]).astype(float)
        carries = table[["rate_diff_carried", "inflation_diff_carried"]].to_numpy(float)
        return np.column_stack([values, (~observed).astype(float), identity, carries])

    def columns(self, selected):
        n = len(self.features)
        return np.array([*selected, *(n+i for i in selected),
                         *range(2*n, 2*n+len(self.currencies)+2)], dtype=int)


def recursive_select(x, y, design, keep, forest):
    """Eliminate economic features with their masks; identities/carries stay fixed.

    Unlike bare-column RFE, numeric values and companion missing flags cannot be
    selected separately. Availability/variation are determined on this fit only.
    """
    n = len(design.features)
    active = [j for j in range(n) if np.ptp(x[:, j]) > 1e-12 or np.ptp(x[:, n+j]) > 0]
    if not active:
        raise ValueError("No varying candidate feature in training")
    if keep < 1:
        raise ValueError("keep must be positive")
    while len(active) > keep:
        columns = design.columns(active)
        estimator = RandomForestRegressor(**forest).fit(x[:, columns], y)
        importance = estimator.feature_importances_[:len(active)] + estimator.feature_importances_[len(active):2*len(active)]
        remove = min(range(len(active)), key=lambda j: (importance[j], active[j]))
        active.pop(remove)
    return active


@dataclass
class GroupFit:
    design: Design
    selected: list[int]
    ridge: Ridge

    def predict(self, table):
        return self.ridge.predict(self.design.transform(table)[:, self.design.columns(self.selected)])


@threadpool_limits.wrap(limits=1)
def fit_candidates(table, train, features, memberships, penalties, *, select=False,
                   keep=10, forest=None):
    """One selection/preprocessing per fit/group, reused across Ridge penalties."""
    currencies = tuple(sorted(table.index.get_level_values("currency").unique()))
    if set(memberships) != set(currencies):
        raise ValueError("Memberships must cover the complete currency axis")
    if not penalties or any(not np.isfinite(p) or p <= 0 for p in penalties):
        raise ValueError("Penalties must be positive")
    groups = table.index.get_level_values("currency").map(memberships).to_numpy()
    y = table.target.to_numpy(float)
    fitted = {float(p): {} for p in penalties}
    records = []
    for group in sorted(set(memberships.values())):
        take = np.asarray(train) & (groups == group)
        if take.sum() < 100 or not np.isfinite(y[take]).all():
            raise ValueError("Insufficient finite training targets in group")
        design = Design.fit(table, take, features, currencies)
        x = design.transform(table)
        selected = recursive_select(x[take], y[take], design, keep, forest) if select else list(range(len(features)))
        columns = design.columns(selected)
        for penalty in penalties:
            ridge = Ridge(alpha=float(penalty)*int(take.sum()), solver="svd").fit(x[take][:, columns], y[take])
            fitted[float(penalty)][group] = GroupFit(design, selected, ridge)
        records.append({"group": int(group), "training_rows": int(take.sum()),
                        "training_last_endpoint": str(table.loc[take, "target_endpoint"].max()),
                        "selected_features": [features[j] for j in selected],
                        "preprocessing": [{"feature": f, "median": float(design.median[j]),
                                           "mean": float(design.mean[j]), "scale": float(design.scale[j])}
                                          for j, f in enumerate(features)]})
    return fitted, records


def predict_groups(fits, table, memberships):
    groups = table.index.get_level_values("currency").map(memberships).to_numpy()
    pred = np.full(len(table), np.nan)
    for group, model in fits.items():
        take = groups == group
        if take.any():
            pred[take] = model.predict(table.loc[take])
    if not np.isfinite(pred).all():
        raise ValueError("Incomplete group predictions")
    return pred


def metrics(predictions, keys=("fold", "model")):
    p = predictions.assign(square=(predictions.actual-predictions.prediction)**2,
                           absolute=(predictions.actual-predictions.prediction).abs())
    by = p.groupby([*keys, "currency"]).agg(n=("actual", "size"), mse=("square", "mean"),
                                           mae=("absolute", "mean")).reset_index()
    by["rmse"] = np.sqrt(by.mse)
    summary = by.groupby(list(keys)).agg(observations=("n", "sum"), currencies=("currency", "nunique"),
                                         rmse=("rmse", "mean"), mae=("mae", "mean")).reset_index()
    return summary, by


def mature_mask(table, cutoff, after=None):
    cutoff = pd.Period(cutoff, "M")
    periods = table.index.get_level_values("period")
    endpoints = pd.PeriodIndex(table.target_endpoint, freq="M")
    mask = np.array(table.eligible_input & np.isfinite(table.target) & (endpoints <= cutoff), copy=True)
    if after is not None:
        mask &= periods > pd.Period(after, "M")
    else:
        mask &= periods <= cutoff
    return mask


def perturb_inputs(table, fit, fraction, seed, global_features, continuous_features):
    """Mask-preserving noise; global innovations are identical within each month."""
    out = table.copy()
    rng = np.random.default_rng(seed)
    periods = out.index.get_level_values("period")
    dates = periods.unique().sort_values()
    for j, feature in enumerate(fit.design.features):
        if feature not in continuous_features:
            continue
        raw = out[feature].to_numpy(float)
        if feature in global_features:
            shocks = pd.Series(rng.normal(size=len(dates)), index=dates).reindex(periods).to_numpy()
        else:
            shocks = rng.normal(size=len(out))
        out[feature] = np.where(np.isfinite(raw), raw+fraction*fit.design.scale[j]*shocks, raw)
    return out
