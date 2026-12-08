import math

import numpy as np
import pandas as pd
import pytest

from fx_forecasting.evaluation.metrics import clark_west_by_currency, summarize_core


def test_clark_west_uses_calendar_lags_and_limits_normal_reference_to_nested_ols():
    predictions = pd.DataFrame({
        "origin": ["2010-01", "2010-02", "2010-04", "2010-07"],
        "currency": "EUR",
        "horizon": 3,
        "credit": False,
        "actual": 0.5,
        "prediction": [1.0, 2.0, 4.0, 5.0],
    })
    forecasts = pd.concat([
        predictions.assign(model="ar1", seed=-1),
        predictions.assign(model="taylor", seed=-1),
        predictions.assign(model="elastic_net", seed=-1),
        predictions.assign(model="nn_shared", seed=0),
        predictions.assign(model="random_walk", seed=-1, prediction=0.0),
    ], ignore_index=True).sample(frac=1, random_state=0)

    result = clark_west_by_currency(forecasts).set_index("model")
    assert set(result.index) == {"ar1", "taylor", "elastic_net", "nn_shared"}
    assert result.n.eq(4).all()
    assert result.hac_lag.eq(2).all()
    assert result.inference_status.eq("ok").all()
    assert result.cw_adjusted_mspe_mean.eq(3.0).all()

    # Calendar residuals are [-2, -1, 0, 1, 0, 0, 2] including absent months.
    # The lag-one cross-product sum is 2 and the lag-two sum is -1.
    expected_se = math.sqrt(10 + 2 * (2 / 3 * 2 - 1 / 3)) / 4
    expected_statistic = 3.0 / expected_se
    np.testing.assert_allclose(result.hac_standard_error, expected_se)
    np.testing.assert_allclose(result.statistic, expected_statistic)
    assert result.loc["ar1", "one_sided_p_nominal"] == pytest.approx(
        0.5 * math.erfc(expected_statistic / math.sqrt(2))
    )
    assert result.loc["taylor", "one_sided_p_nominal"] > 0
    assert result.loc["elastic_net", "inference_scope"] == "descriptive_only"
    assert result.loc[["elastic_net", "nn_shared"], "one_sided_p_nominal"].isna().all()
    assert result.loc["nn_shared", "seed"] == 0

    lag_zero = clark_west_by_currency(forecasts, hac_lag_rule=0)
    np.testing.assert_allclose(lag_zero.hac_standard_error, math.sqrt(10) / 4)


def test_clark_west_flags_constant_adjusted_errors_and_short_samples():
    predictions = pd.DataFrame({
        "model": "ar1", "horizon": 3, "credit": True, "currency": "EUR",
        "actual": 1.0, "prediction": 1.0, "origin": pd.period_range("2020-01", periods=4, freq="M"),
    })
    constant = clark_west_by_currency(predictions).iloc[0]
    short = clark_west_by_currency(predictions.iloc[:3]).iloc[0]

    assert "seed" not in constant.index
    assert constant.inference_status == "zero_variance"
    assert constant.cw_adjusted_mspe_mean == 2.0
    assert constant.hac_standard_error == 0.0
    assert np.isnan(constant.statistic)
    assert np.isnan(constant.one_sided_p_nominal)
    assert short.inference_status == "insufficient_observations"
    assert np.isnan(short.statistic)
    assert np.isnan(short.one_sided_p_nominal)


def test_core_summary_reports_currency_and_observation_weights_and_direction_counts():
    predictions = pd.DataFrame({
        "origin": ["2010-01", "2010-02", "2010-03", "2010-01"],
        "currency": ["EUR", "EUR", "EUR", "BRL"],
        "actual": [2.0, -2.0, 0.0, 4.0],
        "prediction": [1.0, 0.0, 1e-13, -1.0],
        "horizon": 1,
        "credit": False,
    })
    forecasts = pd.concat([
        predictions.assign(model="nn_shared", seed=0),
        predictions.assign(model="random_walk", seed=-1, prediction=0.0),
    ], ignore_index=True)
    groups = {"EUR": "advanced", "BRL": "emerging_and_developing"}

    summary, currency = summarize_core(forecasts, groups)
    neural = summary.loc[summary.model.eq("nn_shared")].set_index("group")
    all_currencies = neural.loc["all"]
    assert all_currencies.n == 4
    assert all_currencies.n_currencies == 2
    assert neural.loc["advanced", "n"] == 3
    assert neural.loc["emerging_and_developing", "n"] == 1
    assert all_currencies.pooled_rmse == pytest.approx(math.sqrt(30 / 4))
    assert all_currencies.rmse_ratio_vs_rw == pytest.approx(math.sqrt(30 / 24))
    assert all_currencies.mean_currency_rmse == pytest.approx((math.sqrt(5 / 3) + 5) / 2)
    assert all_currencies.mean_currency_mae == pytest.approx(3.0)
    assert all_currencies.mean_currency_rmse_ratio_vs_rw == pytest.approx((math.sqrt(5 / 8) + 1.25) / 2)
    assert all_currencies.mean_currency_r2_vs_rw_pct == pytest.approx(-9.375)
    assert all_currencies.median_currency_r2_vs_rw_pct == pytest.approx(-9.375)
    assert all_currencies.n_currencies_beating_rw == 1
    assert all_currencies.direction_accuracy == 0.5
    assert all_currencies.n_direction_correct == 1
    assert all_currencies.n_directional == 2
    assert all_currencies.n_near_zero_prediction == 2
    assert all_currencies.n_near_zero_actual == 1

    random_walk = summary.loc[summary.model.eq("random_walk")]
    assert random_walk.n_directional.eq(0).all()
    assert random_walk.direction_accuracy.isna().all()
    assert random_walk.rmse_ratio_vs_rw.eq(1).all()
    eur_r2 = currency.loc[currency.model.eq("nn_shared") & currency.currency.eq("EUR"), "r2_vs_rw_pct"].item()
    assert eur_r2 == pytest.approx(37.5)


def test_core_summary_rejects_duplicate_monthly_forecasts():
    forecasts = pd.DataFrame({
        "model": "ar1", "horizon": 1, "credit": False, "currency": "EUR",
        "actual": 1.0, "prediction": 1.0, "origin": ["2020-01-01", "2020-01-31"],
    })
    with pytest.raises(ValueError, match="uniquely identify"):
        summarize_core(forecasts, {"EUR": "advanced"})
