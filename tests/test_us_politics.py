"""Tests of the US political / Fed inputs, the forecast comparison and the resampling helpers."""

# Standard library imports
import json

# Third-party library imports
import numpy as np
import pandas as pd
import pytest

# Local application imports
from fx_forecasting.evaluation.context_expanding import run_expanding_screen
from fx_forecasting.evaluation.forecast_comparison import (
    clark_west_pvalue, compare_models, holm_adjust, newey_west_variance, placebo_pvalue)
from fx_forecasting.evaluation.us_politics_experiments import (
    StudySettings, permute_across_currencies, shuffle_years)
from fx_forecasting.features import us_politics
from fx_forecasting.features.us_politics import party_control, rolling_follow_beta, taylor_rule_rate

SETTINGS = us_politics.load_settings()


# --------------------------------------------------------------------------- party control

@pytest.fixture(scope="module")
def control():
    return party_control(pd.period_range("1994-01", "2026-08", freq="M"))


def at(frame, month, column):
    return frame.at[pd.Period(month, "M"), column]


def test_party_transitions(control):
    assert at(control, "1994-12", "us_house_dem") == 1   # 103rd Congress
    assert at(control, "1995-01", "us_house_dem") == 0   # Republican House
    assert at(control, "2001-05", "us_senate_dem") == 0  # 50-50, VP Cheney
    assert at(control, "2001-06", "us_senate_dem") == 1  # Jeffords switch
    assert at(control, "2021-01", "us_senate_dem") == 1  # 50-50, VP Harris
    assert at(control, "2025-01", "us_pres_dem") == 0


def test_divided_government(control):
    assert at(control, "2001-06", "us_divided") == 1
    assert at(control, "2009-06", "us_divided") == 0
    assert at(control, "2015-06", "us_divided") == 1
    assert at(control, "2026-08", "us_divided") == 0


def test_new_president_lasts_twelve_months_and_ignores_reelection(control):
    assert at(control, "2017-01", "us_new_president") == 1
    assert at(control, "2017-12", "us_new_president") == 1
    assert at(control, "2018-01", "us_new_president") == 0
    assert at(control, "2013-01", "us_new_president") == 0


def test_months_to_election(control):
    assert at(control, "2024-11", "us_months_to_election") == 0
    assert at(control, "2024-12", "us_months_to_election") == 23
    assert at(control, "2026-08", "us_months_to_election") == 3


# --------------------------------------------------------------------------- Fed inputs

def test_taylor_rule_at_target_inflation_is_neutral_plus_target():
    rule = taylor_rule_rate(pd.Series([2.0, 4.0]), SETTINGS["taylor_rule"])
    assert rule.tolist() == [4.0, 7.0]  # 2 + 2 + 0.5*0 ; 2 + 4 + 0.5*2


@pytest.fixture
def us_observations():
    months = pd.period_range("1999-01", "2012-12", freq="M")
    policy = np.arange(len(months), dtype=float)   # value = month number: lags are easy to read
    cpi = 100 * np.exp(0.02 * np.arange(len(months)) / 12)
    rows = [{"dataset": "WS_CBPOL", "frequency": "M", "series_id": "M:US", "period": str(m), "value": v}
            for m, v in zip(months, policy)]
    rows += [{"dataset": "WS_LONG_CPI", "frequency": "M", "series_id": "M:US:628", "period": str(m), "value": v}
             for m, v in zip(months, cpi)]
    return pd.DataFrame(rows), months


def test_fed_gap_uses_policy_and_inflation_lags(monkeypatch, us_observations):
    observations, months = us_observations
    monkeypatch.setattr(us_politics, "load_index", lambda name: pd.Series(1.0, index=months))
    sample = json.loads(us_politics.SAMPLE_CONFIG.read_text())
    lagged = us_politics.build_us_political_features(observations, months, sample, SETTINGS)
    unlagged = us_politics.build_us_political_features(observations, months, sample, SETTINGS, lagged=False)
    t = pd.Period("2010-06", "M")
    policy_lag = sample["macro_availability"]["reference_lags_months"]["policy"]
    rule = lagged.at[t, "fed_taylor_gap"] - (months.get_loc(t) - policy_lag)
    rule_now = unlagged.at[t, "fed_taylor_gap"] - months.get_loc(t)
    assert rule == pytest.approx(rule_now)  # constant inflation: only the policy lag differs
    assert np.isnan(lagged.at[months[0], "fed_taylor_gap"])


def test_follow_beta_recovers_slope_and_carries_through_inactive_fed():
    months = pd.period_range("2000-01", "2010-12", freq="M")
    rng = np.random.default_rng(0)
    us = pd.Series(rng.normal(size=len(months)), index=months)
    us.iloc[-24:] = 0.0                              # Fed inactive at the end
    domestic = 0.5 * us + 0.01 * rng.normal(size=len(months))
    beta = rolling_follow_beta(domestic, us, SETTINGS["follow_the_fed"])
    assert beta.iloc[70] == pytest.approx(0.5, abs=0.02)
    assert beta.iloc[-1] == beta.dropna().iloc[-1]     # carried, not missing
    assert beta.iloc[:SETTINGS["follow_the_fed"]["minimum_observations"] - 1].isna().all()


# --------------------------------------------------------------------------- comparison metrics

def make_wide(n_months=60, currencies=("A", "B", "C"), seed=1, signal=0.0):
    rng = np.random.default_rng(seed)
    origin = np.repeat(pd.period_range("2010-01", periods=n_months, freq="M"), len(currencies))
    actual = rng.normal(size=len(origin))
    return pd.DataFrame({"origin": origin, "currency": list(currencies) * n_months, "actual": actual,
                         "baseline": 0.1 * rng.normal(size=len(origin)),
                         "model": signal * actual + 0.1 * rng.normal(size=len(origin))})


def test_gain_equals_difference_of_r2_against_random_walk():
    result = compare_models(make_wide(), "model", "baseline", 1)
    assert result["gain_pp"] == pytest.approx(result["model_r2"] - result["baseline_r2"])
    assert result["months"] == 60 and result["currencies"] == 3


def test_clark_west_detects_informative_model_only():
    informative = make_wide(signal=0.5)
    noise = make_wide(signal=0.0)
    p_signal = clark_west_pvalue(informative.actual, informative.baseline, informative.model, informative.origin, 3)
    p_noise = clark_west_pvalue(noise.actual, noise.baseline, noise.model, noise.origin, 3)
    assert p_signal < 0.01 < p_noise


def test_exclusion_and_window_selection():
    wide = make_wide()
    result = compare_models(wide, "model", "baseline", 1, exclude=["C"], first="2011-01", last="2011-12")
    assert result["currencies"] == 2 and result["months"] == 12


def test_newey_west_without_lags_is_the_variance():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert newey_west_variance(x, 0) == pytest.approx(x.var())


def test_holm_and_placebo_pvalues():
    assert holm_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert placebo_pvalue(1.0, [0.0, 2.0, 0.5]) == pytest.approx(2 / 4)


# --------------------------------------------------------------------------- resampling

def test_shuffle_years_moves_whole_years_and_all_columns_together():
    months = pd.period_range("2000-01", "2004-12", freq="M")
    frame = pd.DataFrame({"a": months.year * 100 + months.month, "b": months.year}, index=months)
    shuffled = shuffle_years(frame, seed=3)
    assert sorted(shuffled.a) == sorted(frame.a)
    assert (shuffled.a // 100 == shuffled.b).all()          # columns stay paired
    assert shuffled.groupby(shuffled.index.year).b.nunique().eq(1).all()  # whole years


def test_permutation_across_currencies_keeps_each_month():
    index = pd.MultiIndex.from_product([pd.period_range("2010-01", periods=3, freq="M"), ["A", "B", "C"]],
                                       names=["period", "currency"])
    frame = pd.DataFrame({"x": np.arange(9.0)}, index=index)
    permuted = permute_across_currencies(frame, seed=0)
    assert (permuted.groupby(level="period").x.sum() == frame.groupby(level="period").x.sum()).all()


# --------------------------------------------------------------------------- expanding window

def synthetic_table(seed=0):
    periods = pd.period_range("1995-01", "2014-12", freq="M")
    index = pd.MultiIndex.from_product([periods, ["A", "B"]], names=["period", "currency"])
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"x": rng.normal(size=len(index))}, index=index)
    table["target"] = 0.3 * table.x + rng.normal(size=len(index))
    table["eligible_input"] = True
    return table


def test_expanding_window_does_not_look_ahead():
    table = synthetic_table()
    forecasts, _ = run_expanding_screen(table, {"m": ("x",)}, 3, eval_start="2010-01")
    changed = table.copy()
    later = changed.index.get_level_values("period") >= pd.Period("2010-01", "M") - 2
    changed.loc[later, "target"] += 100.0            # targets not realised by the 2010 refit
    changed_forecasts, _ = run_expanding_screen(changed, {"m": ("x",)}, 3, eval_start="2010-01")
    first_year = forecasts.refit == "2010-01"
    np.testing.assert_allclose(forecasts[first_year].prediction, changed_forecasts[first_year].prediction)


def test_models_are_fitted_independently():
    table = synthetic_table()
    table["z"] = np.random.default_rng(1).normal(size=len(table))
    alone, _ = run_expanding_screen(table, {"m": ("x",)}, 1)
    together, _ = run_expanding_screen(table, {"m": ("x",), "n": ("x", "z")}, 1)
    np.testing.assert_allclose(alone.prediction, together[together.model == "m"].prediction)


def test_settings_file_loads():
    settings = StudySettings.from_json()
    assert settings.main_horizon in settings.horizons
    assert set(settings.excluded_currencies) == {"ARS", "TRY", "BRL", "RON", "RSD"}
