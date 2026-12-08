import numpy as np
import pandas as pd
import pytest

from fx_forecasting.evaluation.adapted_rfe import mature_mask
from fx_forecasting.evaluation.forecast_angles import (
    analyze_forecasts,
    currency_mean_predictions,
    make_strata,
    select_blend,
)


def test_means_and_stratum_quantiles_use_only_mature_training_rows():
    dates = pd.period_range("2020-01", "2020-08", freq="M")
    index = pd.MultiIndex.from_product([dates, ["AUD", "EUR"]], names=["period", "currency"])
    table = pd.DataFrame({
        "target": [.1, 10., 2., 20., -3., 30., 300., 400., 2.8, 1., 8., 8., 3., 100., 200., 200.],
        "volatility_12m": [1., 10., 2., 20., 3., 30., 999., 999., 2.6, 1., 4., 8., 6., 100., 999., 999.],
        "eligible_input": True,
        "target_endpoint": index.get_level_values("period") + 1,
    }, index=index)
    fold = {"fold": 2, "refit_end": "2020-04", "evaluation_end": "2020-08"}
    train = mature_mask(table, fold["refit_end"])
    score = mature_mask(table, fold["evaluation_end"], after=fold["refit_end"])
    strata = make_strata(table, fold)
    mean_predictions = currency_mean_predictions(table, train, table.loc[score])
    assert strata.origin.unique().tolist() == ["2020-05", "2020-06", "2020-07"]
    np.testing.assert_allclose(mean_predictions, [-.3, 20.] * 3)
    np.testing.assert_allclose(strata.volatility_80_threshold, [2.6, 26.] * 3)
    np.testing.assert_allclose(strata.abs_target_90_threshold, [2.8, 28.] * 3)
    assert strata.high_origin_volatility.tolist() == [False, False, True, False, True, True]
    assert strata.large_realized_move.tolist() == [False, False, True, False, True, True]

    changed = table.copy()
    changed.loc[~train, "target"] = 10_000.
    changed.loc[~(train | score), "volatility_12m"] = 10_000.
    new_strata = make_strata(changed, fold)
    assert new_strata.large_realized_move.all()
    pd.testing.assert_frame_equal(new_strata.drop(columns="large_realized_move"),
                                  strata.drop(columns="large_realized_move"))
    np.testing.assert_array_equal(currency_mean_predictions(changed, train, changed.loc[score]),
                                  mean_predictions)
    aud_train = train & (index.get_level_values("currency") == "AUD")
    with pytest.raises(ValueError, match="lack finite training means"):
        currency_mean_predictions(table, aud_train, table.loc[score])


def test_blend_selection_uses_equal_currency_rmse_and_preserves_endpoints():
    index = pd.MultiIndex.from_tuples([("2020-01", "AUD"), ("2020-02", "AUD"),
                                       ("2020-03", "AUD"), ("2020-03", "EUR")],
                                      names=["period", "currency"])
    tuning = pd.DataFrame({"target": 0.}, index=index)
    baseline = np.array([0., 0., 0., 4.])
    learned = np.array([3., 3., 3., 0.])
    picked, grid = select_blend(tuning, {.1: learned}, baseline, [0, .5, 1])
    assert picked == (1, .1, 1.5)
    np.testing.assert_array_equal(grid.tuning_rmse, [2., 1.75, 1.5])

    tied, tied_grid = select_blend(tuning, {.1: baseline, .2: baseline}, baseline, [1, .5, 0])
    assert tied == (0, .2, 2.)
    assert tied_grid.tuning_rmse.eq(2).all()

    future = pd.DataFrame({"target": [100.]}, index=pd.MultiIndex.from_tuples(
        [("2020-04", "AUD")], names=index.names))
    with_future = pd.concat([tuning, future])
    with_future.loc[("2020-04", "AUD"), "target"] = -1e9
    unchanged, _ = select_blend(with_future.loc[index], {.1: learned}, baseline, [0, .5, 1])
    assert unchanged == picked

    with pytest.raises(ValueError, match="weights"):
        select_blend(tuning, {.1: learned}, baseline, [1.2])
    with pytest.raises(ValueError, match="finite prediction"):
        select_blend(tuning, {.1: learned[:, None]}, baseline, [0])
    with pytest.raises(ValueError, match="finite prediction"):
        select_blend(tuning, {.1: [3., 3., 3., np.inf]}, baseline, [1])


@pytest.fixture
def matched_predictions():
    actuals = pd.DataFrame({
        "fold": [1, 1, 2, 2], "origin": ["2020-01", "2020-02", "2021-01", "2021-01"],
        "currency": ["AUD", "AUD", "AUD", "EUR"], "actual": [1., -2., 0., 3.],
    })
    predictions = pd.concat([
        actuals.assign(model="currency_mean", prediction=[2., -1., 1., 3.]),
        actuals.assign(model="learned", prediction=[1., -2., 0., 5.]),
        actuals.assign(model="zero_change", prediction=0.),
    ], ignore_index=True)
    strata = actuals.drop(columns="actual").assign(
        high_origin_volatility=[True, False, False, True],
        large_realized_move=[False, True, False, False],
    )
    return predictions, strata


def test_scoring_measures_concentration_and_keeps_strata_matched(matched_predictions):
    predictions, strata = matched_predictions
    outputs = analyze_forecasts(predictions.sample(frac=1, random_state=0),
                                strata.sample(frac=1, random_state=1))
    aggregate = outputs["aggregate"].set_index("model")
    learned = aggregate.loc["learned"]
    assert learned.rmse == 1. and learned.pooled_rmse == 1.
    assert aggregate.loc["currency_mean", "rmse"] == .5
    assert aggregate.loc["currency_mean", "pooled_rmse"] == pytest.approx(np.sqrt(.75))
    assert learned.mae == 1. and learned.pooled_mae == .5
    assert learned.mean_bias == -.5
    assert learned.directional_accuracy == 1. and learned.direction_signals == 3
    assert aggregate.loc["zero_change", "direction_signals"] == 0
    assert np.isnan(aggregate.loc["zero_change", "directional_accuracy"])
    assert learned.prediction_sd_to_actual_sd == pytest.approx(
        np.std([1., -2., 0., 5.]) / np.std([1., -2., 0., 3.]))

    currency = outputs["currency"].set_index(["model", "currency"]).loc["learned"]
    assert currency.loc["AUD", "relative_rmse_skill_pct"] == 100.
    assert np.isnan(currency.loc["EUR", "relative_rmse_skill_pct"])
    leave_out = outputs["leave_one_currency_out"].set_index(["model", "omitted_currency"]).loc["learned"]
    assert leave_out.rmse_difference_vs_reference.to_dict() == {"AUD": 2., "EUR": -1.}

    strata_scores = outputs["strata"].pivot(index="stratum", columns="model", values="observations")
    assert strata_scores.nunique(axis=1).eq(1).all()
    assert strata_scores.learned.to_dict() == {"high_origin_volatility": 2, "large_realized_move": 1,
                                              "other_origin_volatility": 2, "other_realized_move": 3}
    assert outputs["fold"].groupby("model").observations.sum().eq(4).all()


def test_scoring_rejects_duplicate_or_unmatched_targets_and_strata(matched_predictions):
    predictions, strata = matched_predictions
    with pytest.raises(ValueError, match="unique"):
        analyze_forecasts(pd.concat([predictions, predictions.iloc[:1]]), strata)
    with pytest.raises(ValueError, match="identical scored keys and actuals"):
        analyze_forecasts(predictions.iloc[1:], strata)
    wrong_actual = predictions.copy()
    wrong_actual.loc[0, "actual"] += 1
    with pytest.raises(ValueError, match="identical scored keys and actuals"):
        analyze_forecasts(wrong_actual, strata)
    with pytest.raises(ValueError, match="exactly the matched forecast keys"):
        analyze_forecasts(predictions, strata.iloc[1:])
