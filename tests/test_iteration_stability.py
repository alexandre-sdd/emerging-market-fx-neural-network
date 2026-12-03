from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from fx_forecasting.evaluation import iteration_stability as stability


def test_return_groups_use_exact_sorted_prefix_and_canonical_labels(monkeypatch):
    dates = pd.period_range("2010-12", "2013-02", freq="M", name="period")
    currencies = pd.Index(["NZD", "EUR", "BRL", "CNY", "AUD", "MXN"], name="currency")
    history = pd.DataFrame(np.random.default_rng(1).normal(size=(len(dates), len(currencies))),
                           index=dates, columns=currencies)
    table = history.stack().rename("fx_change_1m").to_frame()
    cutoff = pd.Period("2012-12", "M")
    seed, fraction = 12, 0.1

    geometry = stability._geometry
    geometry_inputs = []

    def capture(returns, method):
        geometry_inputs.append(returns.copy())
        return geometry(returns, method)

    fit = stability._fit

    def relabel(*args):
        labels, score = fit(*args)
        return 20 - 3 * labels, score

    monkeypatch.setattr(stability, "_geometry", capture)
    expected = history.loc["2011-01":cutoff].sort_index(axis=1)
    shock = np.random.default_rng(seed).normal(size=expected.shape)
    expected = expected + shock * fraction * expected.std(ddof=0).to_numpy()

    original = stability.fit_return_groups(table, cutoff, noise_fraction=fraction, seed=seed)
    changed = table.sample(frac=1, random_state=21)
    changed.loc[changed.index.get_level_values("period") > cutoff, "fx_change_1m"] *= 1e8
    monkeypatch.setattr(stability, "_fit", relabel)
    assert stability.fit_return_groups(changed, cutoff, noise_fraction=fraction, seed=seed) == original
    assert list(original) == sorted(currencies)
    assert original["AUD"] == 0
    for values in geometry_inputs:
        pd.testing.assert_frame_equal(values, expected, check_names=False)

    incomplete = table.drop((pd.Period("2011-02", "M"), "NZD"))
    with pytest.raises(ValueError, match="complete common monthly returns"):
        stability.fit_return_groups(incomplete, cutoff)


def test_correlation_replacement_is_cutoff_fitted_and_keeps_other_columns():
    dates = pd.period_range("2020-01", periods=4, freq="M")
    currencies = ["AUD", "CNY", "EUR"]
    index = pd.MultiIndex.from_product([dates, currencies], names=["period", "currency"])
    records = [(date, left, right, 9, view, offset / 10 + month / 10)
               for view, offset in [("raw", 1), ("median_adjusted", 5)]
               for month, date in enumerate(dates) for left, right in combinations(currencies, 2)]
    pairs = pd.DataFrame(records, columns=["period", "currency_a", "currency_b", "window",
                                           "return_view", "correlation"])
    columns = [f"corr_{anchor}{suffix}" for anchor in ("eur", "cny", "peers")
               for suffix in ("", "_low", "_high")]
    table = pd.DataFrame(-1., index=index, columns=columns)
    table["target"] = np.arange(len(index))
    table["eligible_input"] = table.target % 2 == 0
    groups = dict.fromkeys(currencies, 15)
    cutoff = dates[2]
    output, thresholds = stability.replace_correlations(table, pairs, groups, cutoff,
                                                        minimum_threshold_months=3)

    pd.testing.assert_frame_equal(output.drop(columns=columns), table.drop(columns=columns))
    assert list(output.columns) == list(table.columns)
    aud = output.xs("AUD", level="currency")
    np.testing.assert_allclose(aud.corr_peers, [.1, .2, .3, .4])
    np.testing.assert_array_equal(aud.corr_peers_low, [1., 0., 0., 0.])
    np.testing.assert_array_equal(aud.corr_peers_high, [0., 0., 1., 1.])
    assert output.xs("CNY", level="currency").corr_cny.isna().all()

    future_changed = pairs.copy()
    future_changed.loc[future_changed.period > cutoff, "correlation"] = -.9
    updated, refitted_thresholds = stability.replace_correlations(table, future_changed, groups, cutoff,
                                                                  minimum_threshold_months=3)
    pd.testing.assert_frame_equal(refitted_thresholds, thresholds)
    pd.testing.assert_frame_equal(updated.loc[:cutoff], output.loc[:cutoff])


def test_announcement_lag_respects_effective_dates_and_existing_columns():
    dates = pd.period_range("2020-01", periods=6, freq="M")
    index = pd.MultiIndex.from_product([dates, ["CHF", "EUR"]], names=["period", "currency"])
    level, recent, additional = ("announced_eur_floor_level", "recorded_announcement_recent",
                                 "announced_currency_board")
    table = pd.DataFrame(-1., index=index, columns=[level, recent, additional, "target"])
    registry = {"events": [
        {"id": "start", "currency": "CHF", "public_date": "2020-01-14", "effective_date": "2020-03-02",
         "source_urls": ["https://example.org"]},
        {"id": "end", "currency": "CHF", "public_date": "2020-04-20", "effective_date": "2020-04-20",
         "source_urls": ["https://example.org"]},
    ]}
    settings = {"arrangement_feature_updates": {"start": {level: 1.2, additional: 1}, "end": {level: None}},
                "additional_arrangement_features": {additional: {"units": "indicator"}}}
    result = stability.replace_announcements(table, registry, settings, delay=1, recent=2)

    assert list(result.columns) == list(table.columns)
    pd.testing.assert_series_equal(result.target, table.target)
    chf = result.xs("CHF", level="currency")
    np.testing.assert_allclose(chf[level], [np.nan, np.nan, 1.2, 1.2, np.nan, np.nan])
    np.testing.assert_allclose(chf[recent], [np.nan, 1., 1., 0., 1., 1.])
    np.testing.assert_allclose(chf[additional], [np.nan, np.nan, 1., 1., 1., 1.])
    assert result.xs("EUR", level="currency")[[level, recent, additional]].isna().all().all()


def test_training_noise_preserves_nontraining_rows_and_synchronizes_shared_shocks():
    dates = pd.period_range("2020-01", periods=4, freq="M")
    index = pd.MultiIndex.from_product([dates, ["AUD", "EUR"]], names=["period", "currency"])
    table = pd.DataFrame({
        "shared": [1., 1., 2., 2., np.nan, 3., 200., 200.],
        "local": [3., np.nan, 4., np.inf, 5., 6., 300., 400.],
        "flag": pd.Categorical([1, 1, 0, 0, 1, 0, 1, 0]),
        "target": np.arange(len(index), dtype=float),
        "eligible_input": [True] * 4 + [False] + [True] * 3,
    }, index=index)
    train = np.array([True] * 4 + [False, True, False, False])
    features = ["local", "shared", "flag"]

    def perturb(values):
        return stability.perturb_training(values, train, features, {"shared"}, {"local", "shared"},
                                          fraction=.1, seed=7)

    changed = perturb(table)
    pd.testing.assert_frame_equal(changed.loc[~train], table.loc[~train])
    pd.testing.assert_frame_equal(changed.drop(columns=["local", "shared"]),
                                  table.drop(columns=["local", "shared"]))
    assert np.isnan(changed.loc[(dates[0], "EUR"), "local"])
    assert np.isposinf(changed.loc[(dates[1], "EUR"), "local"])
    for date in dates[:2]:
        shock = (changed.shared - table.shared).loc[date]
        assert shock["AUD"] == shock["EUR"] != 0
    assert changed.loc[(dates[1], "AUD"), "local"] != table.loc[(dates[1], "AUD"), "local"]

    different_future = table.copy()
    different_future.loc[~train, ["local", "shared"]] = 1e12
    pd.testing.assert_frame_equal(perturb(different_future).loc[train], changed.loc[train])
