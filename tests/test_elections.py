"""Tests of the election calendar, its inputs and the placebo."""

# Standard library imports
import json

# Third-party library imports
import pandas as pd
import pytest

# Local application imports
from fx_forecasting.config import PROJECT_ROOT
from fx_forecasting.evaluation.election_study import shift_calendars
from fx_forecasting.features.elections import (
    ELECTION_FEATURES, ETAD_DIR, build_election_features, country_windows, load_election_settings, load_elections)

SETTINGS = load_election_settings()
MONTHS = pd.period_range("2015-01", "2018-12", freq="M")


def vote(iso3, held, scheduled):
    return {"iso3": iso3, "held": pd.Period(held, "M"), "scheduled": pd.Period(scheduled, "M") if scheduled else pd.NaT}


def active(column):
    return [str(m) for m in column.index[column > 0]]


def test_election_on_schedule():
    soon, recent = country_windows(pd.DataFrame([vote("AAA", "2016-06", "2016-06")]), MONTHS, SETTINGS["features"])
    assert active(soon["AAA"]) == ["2016-03", "2016-04", "2016-05"]
    assert active(recent["AAA"]) == ["2016-06", "2016-07", "2016-08"]


def test_snap_election_is_not_known_in_advance():
    elections = pd.DataFrame([vote("AAA", "2016-06", "2018-06"), vote("BBB", "2016-06", None)])
    soon, recent = country_windows(elections, MONTHS, SETTINGS["features"])
    assert active(soon["AAA"]) == [] and active(soon["BBB"]) == []
    assert active(recent["AAA"]) == ["2016-06", "2016-07", "2016-08"]


def test_slightly_early_vote_stops_the_countdown_and_delay_does_not_extend_it():
    elections = pd.DataFrame([vote("AAA", "2016-05", "2016-06"), vote("BBB", "2016-10", "2016-06")])
    soon, _ = country_windows(elections, MONTHS, SETTINGS["features"])
    assert active(soon["AAA"]) == ["2016-03", "2016-04"]
    assert active(soon["BBB"]) == ["2016-03", "2016-04", "2016-05"]


def test_currency_mapping_euro_share_and_china():
    index = pd.MultiIndex.from_product([MONTHS, sorted(SETTINGS["countries"])], names=["period", "currency"])
    elections = pd.DataFrame([vote(i, "2017-09", "2017-09") for i in
                              {c for members in SETTINGS["countries"].values() for c in members} if i != "FRA"])
    elections = pd.concat([elections, pd.DataFrame([vote("FRA", "2015-01", "2015-01")])], ignore_index=True)
    features = build_election_features(elections, index, SETTINGS, {"MXN"})
    t = pd.Period("2017-09", "M")
    assert features.at[(t, "EUR"), "election_recent"] == pytest.approx(0.75)
    assert features.at[(t, "CNY"), "election_recent"] == 0
    assert features.at[(t, "MXN"), "election_recent_x_emde"] == 1
    assert features.at[(t, "NOK"), "election_recent_x_emde"] == 0
    assert features.notna().all().all() and tuple(features.columns) == ELECTION_FEATURES


def test_added_elections_are_sourced_and_roster_is_complete():
    roster = {c["currency"] for c in json.loads((PROJECT_ROOT / "config/research_sample.json").read_text())["currencies"]}
    assert set(SETTINGS["countries"]) == roster
    for entry in SETTINGS["added_elections"]:
        assert entry["source"].startswith("https://") and entry["held"] >= "2023"
        assert entry["scheduled"] >= entry["held"]


def test_placebo_keeps_each_calendar_but_moves_it():
    index = pd.MultiIndex.from_product([MONTHS, ["AUD", "MXN"]], names=["period", "currency"])
    features = pd.DataFrame(0.0, index=index, columns=list(ELECTION_FEATURES))
    features.loc[(slice("2016-06", "2016-08"), slice(None)), "election_recent"] = 1.0
    shifted = shift_calendars(features, seed=0)
    for currency in ("AUD", "MXN"):
        new = shifted.xs(currency, level="currency").election_recent
        assert new.sum() == 3 and active(new) != ["2016-06", "2016-07", "2016-08"]


@pytest.mark.skipif(not (ETAD_DIR / SETTINGS["source"]["file"]).exists(), reason="ETAD file not downloaded")
def test_known_elections_are_in_the_calendar():
    held = load_elections(SETTINGS)
    have = set(zip(held.iso3, held.held.astype(str)))
    assert {("GBR", "2016-06"), ("ISL", "2016-06"), ("CZE", "2018-01")}.isdisjoint(have)  # referendum, ceremonial
    assert {("GBR", "2017-06"), ("MEX", "2018-07"), ("FRA", "2017-04"), ("FRA", "2017-06"), ("JPN", "2026-02"),
            ("NZL", "2023-10")} <= have
    executive = load_elections(SETTINGS, executive_only=True)
    assert ("FRA", "2017-06") not in set(zip(executive.iso3, executive.held.astype(str)))
    assert not held.duplicated(["iso3", "held", "scheduled"]).any()
