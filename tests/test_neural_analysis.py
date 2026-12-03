"""Equal-currency error scaling and paired block comparisons."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_neural_project import ratio_scores, bootstrapped_ratios, holm_reference


def test_relative_error_uses_currency_normalization_before_averaging():
    cube = np.tile(np.array([[[1., 4.], [100., 25.]]]), (24, 1, 1))
    np.testing.assert_allclose(ratio_scores(cube, 0), [1., 1.25])


def test_identical_forecasts_have_zero_paired_difference_in_every_block_draw():
    months = pd.period_range("2010-01", periods=36, freq="M").astype(str)
    rows = []
    for i, month in enumerate(months):
        for currency, multiplier in [("A", 1.), ("B", 2.)]:
            actual = multiplier * (1 + np.sin(i))
            for model, prediction in [("random_walk", 0.), ("first", .5), ("second", .5)]:
                rows.append({"origin": month, "currency": currency, "model": model,
                             "actual": actual, "prediction": prediction})
    names, point, draws = bootstrapped_ratios(pd.DataFrame(rows), {"seed": 42, "reps": 20, "block_months": 12})
    i, j = names.index("first"), names.index("second")
    assert point[i] == point[j]
    np.testing.assert_array_equal(draws[:, i], draws[:, j])
    np.testing.assert_array_equal(draws[:, names.index("random_walk")], np.ones(20))
    np.testing.assert_allclose(holm_reference([.01, .04, .9, np.nan]), [.03, .08, .9, np.nan], equal_nan=True)
