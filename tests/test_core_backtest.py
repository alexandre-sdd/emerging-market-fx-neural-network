"""Dated preprocessing, calibration and scoring for the core neural experiment."""

import copy

import numpy as np
import pandas as pd

from fx_forecasting.data.panel import LOCAL_FEATURES, GLOBAL_FEATURES
from fx_forecasting.evaluation.backtest import (
    CoreDesign, feature_names, balanced_weights, train_mask, score_mask, calibrate, fit_origin,
)


def fixture():
    currencies = ["A", "B", "C", "D"]
    dates = pd.period_range("2000-01", "2014-12", freq="M")
    index = pd.MultiIndex.from_product([dates, currencies], names=["period", "currency"])
    rng = np.random.default_rng(14)
    table = pd.DataFrame(rng.normal(size=(len(index), 10)), index=index, columns=[*LOCAL_FEATURES, *GLOBAL_FEATURES])
    for feature in GLOBAL_FEATURES:
        table[feature] = np.repeat(rng.normal(size=len(dates)), len(currencies))
    table.loc[table.index.get_level_values("currency") == "B", "rate_diff"] = np.nan
    table["rate_diff_carried"] = 0.; table["inflation_diff_carried"] = 0.
    table["eligible_input"] = True
    for h in [1, 3, 12]:
        table[f"target_{h}m"] = table.fx_change_1m + .1 * rng.normal(size=len(index))
    config = {"minimum_training_rows_per_currency": 36,
              "calibration": {"initial_fit_end": "2004-12", "validation_start": "2005-01", "validation_target_end": "2006-12"},
              "elastic_net": {"alpha_grid": [.01], "l1_ratio_grid": [.5], "max_iter": 10000, "tol": 1e-5},
              "neural": {"seeds": [0], "hidden": 3, "embedding_dim": 2, "calibration_max_epochs": 3,
                         "patience": 2, "learning_rate": .01, "l2": .001, "gradient_clip": 5.}}
    return table, config, currencies


def test_core_whitelist_and_training_only_preprocessing():
    table, _, currencies = fixture()
    training = train_mask(table, 3, "2004-12")
    ids = table.index.get_level_values("currency").map(dict(zip(currencies, range(4)))).to_numpy()
    target = table.target_3m.to_numpy()
    first = CoreDesign.fit(table, training, feature_names(True), target[training], ids[training])
    changed = table.copy()
    changed.loc[~training, list(feature_names(True))] = 1e10
    second = CoreDesign.fit(changed, training, feature_names(True), target[training], ids[training])
    assert first.metadata() == second.metadata()
    np.testing.assert_array_equal(first.transform(table.loc[training]), second.transform(changed.loc[training]))
    assert first.transform(table).shape[1] == 14
    no_credit = CoreDesign.fit(table, training, feature_names(False), target[training], ids[training])
    assert no_credit.transform(table).shape[1] == 12
    assert set(feature_names(True)) == set(LOCAL_FEATURES) | set(GLOBAL_FEATURES)
    assert set(feature_names(True)) - set(feature_names(False)) == {"usd_credit_log_stock", "usd_credit_yoy"}
    assert table.rate_diff.isna().any() and np.isfinite(first.transform(table)).all()


def test_training_target_maturity_and_minimum_history_are_enforced():
    table, _, _ = fixture()
    cutoff = pd.Period("2004-12", "M")
    training = train_mask(table, 12, cutoff)
    periods = table.index.get_level_values("period")
    assert (periods[training] + 12).max() <= cutoff
    late = (table.index.get_level_values("currency") == "D") & (periods < cutoff - 20)
    table.loc[late, "eligible_input"] = False
    training = train_mask(table, 12, cutoff)
    score = score_mask(table, 12, cutoff, training)
    assert "D" not in table.loc[score].index.get_level_values("currency")
    weights = balanced_weights(np.array([0, 0, 0, 1]))
    assert weights[:3].sum() == weights[3]


def test_post_calibration_data_cannot_change_hyperparameters_or_epochs():
    table, config, currencies = fixture()
    before = calibrate(table, 3, True, config, currencies)
    changed = table.copy()
    future = changed.index.get_level_values("period") >= pd.Period("2007-01", "M")
    changed.loc[future, [*feature_names(True), "target_3m"]] = 1e8
    after = calibrate(changed, 3, True, copy.deepcopy(config), currencies)
    assert before == after
    assert before["latest_training_endpoint"] <= "2004-12"
    assert before["latest_validation_endpoint"] <= "2006-12"


def test_future_targets_and_later_features_cannot_change_fitted_forecasts():
    table, config, currencies = fixture()
    calibration = calibrate(table, 3, True, config, currencies)
    origin = pd.Period("2007-01", "M")
    before, metadata_before, _ = fit_origin(table, 3, True, origin, config, calibration, currencies)
    changed = table.copy(); periods = changed.index.get_level_values("period")
    changed.loc[(periods + 3) > origin, "target_3m"] = 1e9
    changed.loc[periods > origin, list(feature_names(True))] = 1e8
    after, metadata_after, _ = fit_origin(changed, 3, True, origin, config, calibration, currencies)
    np.testing.assert_array_equal(before.prediction, after.prediction)
    assert metadata_before == metadata_after
    assert metadata_after["latest_training_endpoint"] <= str(origin)
    assert not np.array_equal(before.actual, after.actual)
