"""Dated feature lists and forecast invariants for the incremental runner."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_clustering_iteration import assert_matched, fit_fold


def example():
    dates = pd.period_range("2000-01", "2014-12", freq="M")
    index = pd.MultiIndex.from_product([dates, ["A", "B", "C", "D"]], names=["period", "currency"])
    rng = np.random.default_rng(8)
    local = rng.normal(size=len(index))
    shared = np.repeat(rng.normal(size=len(dates)), 4)
    table = pd.DataFrame({"local": local, "shared": shared, "target": local + shared,
                          "rate_diff_carried": 0., "inflation_diff_carried": 0.,
                          "eligible_input": True}, index=index)
    table["target_endpoint"] = index.get_level_values("period") + 3
    fold = {"fold": 1, "initial_fit_end": "2009-12", "refit_end": "2011-12", "evaluation_end": "2014-12"}
    return table, fold, {"A": 0, "B": 0, "C": 1, "D": 1}


def test_initial_and_refit_feature_lists_and_maturity_are_distinct():
    table, fold, groups = example()
    prediction, grid, metadata = fit_fold(table, table, fold, groups, groups,
                                          ("local",), ("shared",), [.01, .1], "example")
    assert metadata["initial_features"] == ["local"]
    assert metadata["refit_features"] == ["shared"]
    assert len(grid) == 2
    for stage, cutoff in [("initial_groups", "2009-12"), ("refit_groups", "2011-12")]:
        assert all(pd.Period(r["training_last_endpoint"], "M") <= pd.Period(cutoff, "M") for r in metadata[stage])
    assert prediction.origin.min() == "2012-01"
    assert prediction.origin.max() == "2014-09"


def test_later_inputs_and_outcomes_do_not_change_fit_or_earlier_forecasts():
    table, fold, groups = example()
    args = (fold, groups, groups, ("local", "shared"), ("local", "shared"), [.01, .1], "example")
    before, grid1, metadata1 = fit_fold(table, table, *args)
    changed = table.copy()
    later = changed.index.get_level_values("period") > pd.Period("2013-01", "M")
    changed.loc[later, ["local", "shared", "target"]] = 1e9
    after, grid2, metadata2 = fit_fold(changed, changed, *args)
    assert metadata1 == metadata2
    assert grid1 == grid2
    pd.testing.assert_frame_equal(before.loc[before.origin.le("2013-01")], after.loc[after.origin.le("2013-01")])


def test_scoring_guard_rejects_equal_length_but_different_targets():
    import pytest

    table, fold, groups = example()
    prediction, _, _ = fit_fold(table, table, fold, groups, groups,
                                ("local",), ("local",), [.1], "A_baseline")
    changed = prediction.copy()
    changed["model"] = "other"
    changed.loc[0, "actual"] += 1
    with pytest.raises(AssertionError):
        assert_matched(pd.concat([prediction, changed], ignore_index=True))
