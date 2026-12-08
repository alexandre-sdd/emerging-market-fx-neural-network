"""Chronological blend selection and conservative progression decisions."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_forecast_diagnostics import fit_blended_fold, progression_gate, write_analysis_tables


def example():
    periods = pd.period_range("2000-01", "2014-12", freq="M")
    index = pd.MultiIndex.from_product([periods, ["A", "B", "C", "D"]], names=["period", "currency"])
    rng = np.random.default_rng(21)
    feature = rng.normal(size=len(index))
    table = pd.DataFrame({"feature": feature, "target": feature + rng.normal(size=len(index)),
                          "eligible_input": True, "rate_diff_carried": 0., "inflation_diff_carried": 0.}, index=index)
    table["target_endpoint"] = index.get_level_values("period") + 3
    fold = {"fold": 1, "initial_fit_end": "2009-12", "refit_end": "2011-12", "evaluation_end": "2014-12"}
    groups = {"A": 0, "B": 0, "C": 1, "D": 1}
    return table, fold, groups


def test_unseen_later_values_cannot_change_blend_selection_or_earlier_forecasts():
    table, fold, groups = example()
    args = (fold, groups, groups, ("feature",), ("feature",), [.01, .1, 1.], [0., .5, 1.], "blend")
    before, grid_before, metadata_before = fit_blended_fold(table, table, *args)
    changed = table.copy()
    later = changed.index.get_level_values("period") > pd.Period("2013-01", "M")
    changed.loc[later, ["target", "feature"]] = 1e8
    after, grid_after, metadata_after = fit_blended_fold(changed, changed, *args)
    pd.testing.assert_frame_equal(grid_before, grid_after)
    assert metadata_before == metadata_after
    pd.testing.assert_frame_equal(before.loc[before.origin.le("2013-01")], after.loc[after.origin.le("2013-01")])
    for stage, cutoff in [("initial_groups", "2009-12"), ("refit_groups", "2011-12")]:
        assert all(pd.Period(r["training_last_endpoint"], "M") <= pd.Period(cutoff, "M") for r in metadata_after[stage])


def test_zero_weight_is_exact_currency_mean_fallback_with_deterministic_tie_break():
    table, fold, groups = example()
    table["target"] = table.index.get_level_values("currency").map({"A": 1., "B": 2., "C": 3., "D": 4.})
    p, _, metadata = fit_blended_fold(table, table, fold, groups, groups,
                                     ("feature",), ("feature",), [.01, .1, 1.], [0., .5, 1.], "blend")
    assert metadata["weight"] == 0.
    assert metadata["penalty"] == 1.
    np.testing.assert_array_equal(p.prediction, p.actual)


def test_positive_point_estimate_is_insufficient_for_progression():
    records = []
    for fold in [1, 2, 3]:
        for currency in ["A", "B"]:
            for model, prediction in [("currency_mean", 0.), ("candidate", .5)]:
                records.append({"fold": fold, "origin": f"200{fold}-01", "currency": currency,
                                "model": model, "actual": 2., "prediction": prediction})
    predictions = pd.DataFrame(records)
    intervals = pd.DataFrame({"model": ["candidate"] * 2, "reference": ["currency_mean"] * 2,
                              "block_months": [6, 12], "conditional_block_high": [.1, .2]})
    spec = {"candidate": "candidate", "reference": "currency_mean", "minimum_currency_wins": 2, "minimum_fold_wins": 2}
    decision = progression_gate(predictions, intervals, spec)
    assert not decision["passed"]
    assert not decision["criteria"]["both_conditional_upper_bounds_negative"]
    assert decision["currency_wins"] == 2
    intervals["conditional_block_high"] = -.1
    assert progression_gate(predictions, intervals, spec)["passed"]


def test_subgroup_metrics_and_per_row_labels_survive_export_separately(tmp_path):
    labels = pd.DataFrame({"fold": [1, 1], "origin": ["2020-01", "2020-02"],
                           "currency": ["A", "A"], "large_realized_move": [False, True]})
    summary = pd.DataFrame({"stratum": ["large_realized_move", "other_realized_move"],
                            "model": ["candidate", "candidate"], "rmse": [3., 1.]})
    write_analysis_tables({"strata": summary}, labels, tmp_path)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "strata.csv"), labels)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "strata_summary.csv"), summary)
