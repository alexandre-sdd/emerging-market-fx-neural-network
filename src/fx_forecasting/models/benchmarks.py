"""Currency-specific OLS for the direct AR and Taylor fundamentals benchmarks."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CurrencyOLS:
    """Coefficients indexed by currency ID, with the intercept in column zero."""

    coefficients: np.ndarray
    row_counts: np.ndarray

    def predict(self, x: np.ndarray, ids: np.ndarray) -> np.ndarray:
        x, ids = _design_inputs(x, ids, len(self.row_counts))
        if x.shape[1] != self.coefficients.shape[1] - 1:
            raise ValueError("Predictors must match the fitted feature count")
        if np.any(self.row_counts[ids] == 0):
            raise ValueError("Cannot forecast a currency with no fitted training rows")
        coefficients = self.coefficients[ids]
        return coefficients[:, 0] + np.einsum("ij,ij->i", x, coefficients[:, 1:])


def _design_inputs(x: np.ndarray, ids: np.ndarray, n_currencies: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    ids = np.asarray(ids)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Predictors must form a finite array of rows by features")
    if ids.shape != (len(x),) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected one integer currency ID per row")
    if np.any((ids < 0) | (ids >= n_currencies)):
        raise ValueError("Currency IDs must be in the fitted currency universe")
    return x, ids


def fit_ols_by_currency(
    x: np.ndarray, y: np.ndarray, ids: np.ndarray, n_currencies: int,
) -> CurrencyOLS:
    """Fit independent intercept-inclusive OLS using the supplied training rows.

    The caller selects matured rows, supplies the horizon-specific predictors,
    and checks the required training count. Absent currencies have zero rows
    and undefined coefficients rather than an implicit fallback forecast.
    """
    if not isinstance(n_currencies, (int, np.integer)) or n_currencies < 1:
        raise ValueError("Expected a positive number of currencies")
    x, ids = _design_inputs(x, ids, n_currencies)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite target per row")

    design = np.column_stack((np.ones(len(x)), x))
    row_counts = np.zeros(n_currencies, dtype=int)
    coefficients = np.full((n_currencies, design.shape[1]), np.nan)
    for currency_id in np.unique(ids):
        currency_rows = ids == currency_id
        row_counts[currency_id] = currency_rows.sum()
        coefficients[currency_id], *_ = np.linalg.lstsq(
            design[currency_rows], y[currency_rows], rcond=None,
        )
    return CurrencyOLS(coefficients, row_counts)
