import numpy as np
import pytest

from fx_forecasting.models.benchmarks import fit_ols_by_currency


def test_currency_ols_uses_separate_coefficients_and_only_supplied_training_rows():
    x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 3.0, 3.0])
    y = np.array([1.0, 3.0, 5.0, -2.0, -3.0, -4.0, 1000.0, -1000.0])
    ids = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    matured = np.arange(len(y)) < 6

    fit = fit_ols_by_currency(x[matured], y[matured], ids[matured], 2)
    np.testing.assert_allclose(fit.coefficients, [[1.0, 2.0], [-2.0, -1.0]])
    np.testing.assert_array_equal(fit.row_counts, [3, 3])
    forecast = fit.predict(x[~matured], ids[~matured])
    np.testing.assert_allclose(forecast, [7.0, -5.0])

    y[~matured] *= -1000
    refit = fit_ols_by_currency(x[matured], y[matured], ids[matured], 2)
    np.testing.assert_array_equal(refit.predict(x[~matured], ids[~matured]), forecast)


def test_currency_ols_handles_rank_deficiency_and_rejects_unknown_currencies():
    x = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    fit = fit_ols_by_currency(x, [1.0, 3.0, 5.0], [0, 0, 0], 2)

    np.testing.assert_allclose(fit.predict([[3.0, 3.0]], [0]), [7.0])
    assert fit.row_counts[1] == 0
    assert np.isnan(fit.coefficients[1]).all()
    with pytest.raises(ValueError, match="no fitted training rows"):
        fit.predict([[3.0, 3.0]], [1])
    with pytest.raises(ValueError, match="currency universe"):
        fit.predict([[3.0, 3.0]], [2])
    with pytest.raises(ValueError, match="integer currency ID"):
        fit.predict([[3.0, 3.0]], [0.5])
