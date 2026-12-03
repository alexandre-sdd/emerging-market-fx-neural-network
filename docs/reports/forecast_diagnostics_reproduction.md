# Reproduce the two-round forecast diagnostics

The [frozen specification](../../config/forecast_diagnostics.json) reuses the
Nov 17 input bundle and Nov 30 clustering iteration. No predictor downloads,
notebook reruns, new holdout, or neural training are involved.

Run from the repository root:

```bash
.venv/bin/python scripts/run_forecast_diagnostics.py
MPLBACKEND=Agg .venv/bin/python scripts/build_forecast_diagnostics_report.py
```

The first command verifies the earlier manifests, rebuilds 18-month correlations
and cutoff-fitted flags, reruns pooled 43-to-10 forest selection at four dates,
and fits matched pooled/grouped Ridge. If the saved gate fails, it moves to
the predefined mean-anchored blend. Its five weights and four Ridge penalties
are selected together using only each preceding tuning period. All candidates
score the same 4,172 untrimmed target observations across 39 currencies.

The report command writes the detailed Markdown report, two figures and
`output/pdf/fx_forecast_diagnostics_2026-11-30.pdf`. It verifies source and output
hashes, the saved test summary, a two-page PDF and required result text. It renders
both pages to `tmp/pdfs/forecast_diagnostics_2026-11-30/` using PDFium; system
Poppler was unavailable. Report dependencies are in the project's `reports` extra:

```bash
.venv/bin/python -m pip install -e '.[reports]'
```

## Reanalyze without repeating fits

```bash
.venv/bin/python scripts/run_forecast_diagnostics.py --analysis-only
```

This verifies saved predictions and their inputs/dependencies, regenerates
aggregate, currency, fold and subgroup metrics, and leaves the fitted forecasts
unchanged. It separates `strata.csv` (row labels) from `strata_summary.csv`
(subgroup scores). A changed fitting dependency fails rather than silently
reusing stale forecasts. Use a new output directory for a new specification.

Review caught an export collision in the first completed fit run. The correction
was restricted to exports and this refresh CLI. The original fitting source is
archived as `fit_runner_snapshot.py` with its original SHA in `fit_provenance`.
The final analysis refresh used no model refits. Current source/output hashes and
the model-fitting source hash are recorded separately in the final manifest.

## Checks and limitations

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg .venv/bin/python -m pytest \
  tests/test_forecast_angles.py tests/test_forecast_diagnostics.py \
  tests/test_clustering_iteration.py tests/test_iteration_stability.py \
  tests/test_adapted_rfe.py tests/test_currency_context.py \
  tests/test_literature_screen.py tests/test_currency_clustering.py \
  -k 'not dtw_optional' -q
```

46 relevant tests passed after the export correction. The optional DTW integration
was excluded; no full-suite pass is claimed. Tests cover mature training means,
dated selection/tuning, future invariance, exact mean fallback, threshold timing,
matched targets/subgroups, scoring concentration and separate label/summary exports.

The fit used the previous temporary runtime to avoid macOS-offloaded files:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/fx-context-mpl LOKY_MAX_CPU_COUNT=1 \
.venv/bin/python -S -u /private/tmp/fx-runtime-20261130/run.py \
scripts/run_forecast_diagnostics.py
```

Substitute the report script or add `--analysis-only` for those stages. The
temporary paths are machine-specific; a hydrated environment can use the normal
commands. Core versions are Python 3.15.2, NumPy 2.5.4, SciPy 1.18.1,
scikit-learn 1.9.1 and pandas 3.1.1. The report uses Matplotlib 3.11.0,
ReportLab 5.1.0 and pypdfium2 5.15.2. The original virtual environment was unchanged.

All historical periods were previously inspected. Paired six/twelve-month block
intervals condition on saved fitted predictions. Leaving out a currency is a
score sensitivity, not refitting without it. Large-realized-move strata are
post-outcome diagnostics, never forecast inputs. [Independent review](forecast_diagnostics_review_2026-11-30.md).
