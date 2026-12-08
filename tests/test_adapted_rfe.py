"""Timing, mask and selection invariants for the Nicole-method adaptation."""

import numpy as np
import pandas as pd

from fx_forecasting.evaluation.adapted_rfe import (
    Design, fit_candidates, predict_groups, mature_mask, perturb_inputs, metrics,
)


def fixture_table():
    dates = pd.period_range("2000-01", periods=180, freq="M")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["period", "currency"])
    rng = np.random.default_rng(42)
    a = rng.normal(size=len(index))
    out = pd.DataFrame({"local": a, "global": np.repeat(rng.normal(size=len(dates)), 2),
                        "flag": np.tile([0., 1.], len(dates)), "late": np.nan,
                        "rate_diff_carried": 0., "inflation_diff_carried": 0.,
                        "target": 2*a+rng.normal(scale=.1, size=len(index)),
                        "eligible_input": True}, index=index)
    out["target_endpoint"] = index.get_level_values("period")+3
    return out


def test_future_availability_and_outcomes_cannot_change_fits_or_earlier_predictions():
    table = fixture_table(); cutoff = "2004-12"
    train = mature_mask(table, cutoff)
    changed = table.copy(); future = changed.index.get_level_values("period") > pd.Period(cutoff, "M")
    changed.loc[future, ["local", "global", "late", "target"]] = 1e6
    features = ("local", "global", "late")
    forest = dict(n_estimators=5, max_depth=3, min_samples_leaf=5, random_state=0, n_jobs=1)
    kwargs = dict(features=features, memberships={"A": 0, "B": 0}, penalties=[.01], select=True, keep=1, forest=forest)
    f1, r1 = fit_candidates(table, train, **kwargs); f2, r2 = fit_candidates(changed, train, **kwargs)
    assert r1 == r2
    np.testing.assert_array_equal(f1[.01][0].ridge.coef_, f2[.01][0].ridge.coef_)
    past = table.loc[~future]
    np.testing.assert_array_equal(predict_groups(f1[.01], past, {"A": 0, "B": 0}), predict_groups(f2[.01], past, {"A": 0, "B": 0}))
    assert "late" not in r1[0]["selected_features"]


def test_all_future_actuals_leave_forecasts_unchanged_and_scores_use_actual_tails():
    table = fixture_table(); train = mature_mask(table, "2009-12")
    fits, _ = fit_candidates(table, train, ("local",), {"A": 0, "B": 1}, [.01])
    future = table.loc[~train].copy()
    before = predict_groups(fits[.01], future, {"A": 0, "B": 1})
    future["target"] = 1e9
    np.testing.assert_array_equal(before, predict_groups(fits[.01], future, {"A": 0, "B": 1}))
    scores, _ = metrics(pd.DataFrame({"fold": [1], "model": ["zero"], "currency": ["A"], "actual": [1e9], "prediction": [0.]}))
    assert scores.rmse.iloc[0] == 1e9


def test_mature_calendar_splits_purge_unrealized_targets():
    table = fixture_table()
    train = mature_mask(table, "2004-12")
    tuning = mature_mask(table, "2006-12", after="2004-12")
    assert table.loc[train, "target_endpoint"].max() == pd.Period("2004-12", "M")
    assert table.loc[train].index.get_level_values("period").max() == pd.Period("2004-09", "M")
    assert table.loc[tuning].index.get_level_values("period").min() == pd.Period("2005-01", "M")
    assert not (train & tuning).any()


def test_global_noise_is_month_synchronized_and_preserves_flags_and_unknowns():
    table = fixture_table(); train = mature_mask(table, "2004-12")
    table.loc[table.index[1], "local"] = np.nan
    fits, _ = fit_candidates(table, train, ("local", "global", "late", "flag"), {"A": 0, "B": 0}, [.01])
    noisy = perturb_inputs(table, fits[.01][0], .1, 3, {"global"}, {"local", "global", "late"})
    delta = noisy["global"]-table["global"]
    assert delta.groupby(level="period").nunique().eq(1).all()
    assert table[["local", "late"]].isna().equals(noisy[["local", "late"]].isna())
    pd.testing.assert_series_equal(table.flag, noisy.flag)
    pd.testing.assert_series_equal(table.target, noisy.target)
    assert not table["local"].equals(noisy["local"])


def test_feature_and_missingness_companions_are_selected_together():
    table = fixture_table(); train = mature_mask(table, "2004-12")
    design = Design.fit(table, train, ("local", "global", "late"), ("A", "B"))
    assert design.columns([1]).tolist() == [1, 4, 6, 7, 8, 9]
    before = design.transform(table.loc[train])
    changed = table.copy(); changed.loc[~train, "late"] = 20.
    other = Design.fit(changed, train, design.features, design.currencies)
    np.testing.assert_array_equal(before, other.transform(changed.loc[train]))
