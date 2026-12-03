# Reproduce the incremental clustering checks

Run from the repository root with the existing cached data and report dependencies.
No source downloads are performed. The experiment checks the hashes in both
earlier bundles before using them.

```bash
.venv/bin/python scripts/run_clustering_iteration.py
```

The frozen [configuration](../../config/clustering_iteration.json) defines the
dated pooled feature lists, three chronological folds, matched contrasts,
6/12/18-month sensitivities, effect-aware extra disclosure month, eighty noisy
partitions, twenty routing-refit scenarios and two limited selection refits.
The run fails if clean partitions, correlations, announcements or reconstructed
pooled forecasts disagree with the previous snapshots. The output directory is
`reports/forecasting/clustering_iteration_2026-11-30/`.

Build the short report and its two figures from the verified results:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/build_clustering_iteration_readout.py
```

The report builder verifies result, source and implementation hashes. Its saved
test summary describes the November 30 check; it does not silently claim that a
different environment has passed tests. To validate the relevant code again:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg .venv/bin/python -m pytest \
  tests/test_clustering_iteration.py tests/test_iteration_stability.py \
  tests/test_adapted_rfe.py tests/test_currency_context.py \
  tests/test_literature_screen.py tests/test_currency_clustering.py \
  -k 'not dtw_optional' -q
```

The optional DTW integration is outside this iteration. No new full-suite pass
is claimed. The dated validation metadata, exact command and source hashes are
saved in `assets/clustering_iteration_validation_2026-11-30.json`.

## Local runtime used on November 30

macOS had offloaded parts of the original virtual environment. This run reused
the previous SHA-verified exact-version wheels in
`/private/tmp/fx-runtime-20261130`, leaving the original environment unchanged.
Its package manifest records Python 3.15.2, NumPy 2.5.4, SciPy 1.18.1,
scikit-learn 1.9.1, pandas 3.1.1, PyArrow 26.0.1, joblib 1.6.0 and
threadpoolctl 3.8.0. A temporary bundled-font cache avoided the offloaded system
font scan. While these temporary files remain available, the actual commands are:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/fx-context-mpl LOKY_MAX_CPU_COUNT=1 \
.venv/bin/python -S -u /private/tmp/fx-runtime-20261130/run.py \
scripts/run_clustering_iteration.py

MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/fx-context-mpl LOKY_MAX_CPU_COUNT=1 \
.venv/bin/python -S -u /private/tmp/fx-runtime-20261130/run.py \
scripts/build_clustering_iteration_readout.py
```

Temporary paths are a workaround for this machine, not portable dependencies.
A hydrated installation with the recorded versions can use the standard commands.

## Interpretation and review

The [ledger](clustering_iteration_ledger_2026-11-30.md) records the questions
before new scoring. [Independent review](clustering_iteration_review_2026-11-30.md)
checks timing, scored cells and interpretation. No fresh holdout, revised-vintage
solution, carry-profit result or full joint RFE-pipeline noise claim is implied.

The review identified configuration fields that relied on helper defaults.
They are now passed explicitly; the final rerun is compared with the initial
outputs to confirm that the fix changes no scores or predictions.
