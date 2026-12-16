"""Tests of the country geopolitical risk inputs and their placebo."""

# Standard library imports
import json

# Third-party library imports
import numpy as np
import pandas as pd
import pytest

# Local application imports
from fx_forecasting.config import PROJECT_ROOT
from fx_forecasting.evaluation.country_risk_study import reassign_countries
from fx_forecasting.features.country_risk import (
    WORLD, build_country_risk_features, load_country_risk_settings, load_currency_risk)

SETTINGS = load_country_risk_settings()
OPTIONS = SETTINGS["features"]


@pytest.fixture
def risk():
    months = pd.period_range("1990-01", "2005-12", freq="M")
    values = np.random.default_rng(0).gamma(2.0, 0.1, size=(len(months), 4))
    return pd.DataFrame(values, index=months, columns=["AUD", "JPY", "GBP", WORLD])


@pytest.fixture
def index():
    return pd.MultiIndex.from_product([pd.period_range("1998-01", "2005-12", freq="M"), ["AUD", "GBP", "JPY", "NZD"]],
                                      names=["period", "currency"])


def test_level_matches_hand_calculation_with_one_month_lag(risk, index):
    features = build_country_risk_features(risk, index, OPTIONS)
    t = pd.Period("2003-06", "M")
    x = np.log(OPTIONS["log_offset_percent"] + risk["JPY"])
    recent, past = x[t - 3:t - 1], x[t - 63:t - 4]
    assert len(recent) == 3 and len(past) == 60
    assert features.at[(t, "JPY"), "cgpr_level"] == pytest.approx((recent.mean() - past.mean()) / past.std())


def test_current_and_future_index_never_enter(risk, index):
    t = pd.Period("2003-06", "M")
    changed = risk.copy()
    changed.loc[t:] = 50.0
    before = build_country_risk_features(risk, index, OPTIONS).loc[:t]
    pd.testing.assert_frame_equal(before, build_country_risk_features(changed, index, OPTIONS).loc[:t])


def test_uncovered_currency_is_missing(risk, index):
    features = build_country_risk_features(risk, index, OPTIONS)
    assert features.xs("NZD", level="currency").isna().all().all()
    assert features.xs("AUD", level="currency").notna().all().all()


def test_placebo_moves_every_country_and_keeps_the_world(risk):
    placebo = reassign_countries(risk, seed=1)
    assert placebo[WORLD].equals(risk[WORLD])
    for currency in ("AUD", "JPY", "GBP"):
        assert not placebo[currency].equals(risk[currency])
        assert any(placebo[currency].equals(risk[other].rename(currency)) for other in ("AUD", "JPY", "GBP"))


def test_country_map_matches_the_roster_and_euro_is_a_mean(tmp_path):
    roster = {c["currency"] for c in json.loads((PROJECT_ROOT / "config/research_sample.json").read_text())["currencies"]}
    assert set(SETTINGS["countries"]) <= roster and len(SETTINGS["countries"]) == 29
    countries = sorted({c for members in SETTINGS["countries"].values() for c in members})
    raw = pd.DataFrame(np.arange(2.0 * len(countries)).reshape(2, -1), columns=countries, index=["2000-01", "2000-02"])
    raw[WORLD] = 100.0
    raw.rename_axis("month").to_csv(tmp_path / "c.csv")
    loaded = load_currency_risk(SETTINGS, tmp_path / "c.csv")
    assert loaded["EUR"].iloc[0] == pytest.approx(raw[SETTINGS["countries"]["EUR"]].iloc[0].mean())
