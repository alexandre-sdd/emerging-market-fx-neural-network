# Reproduce the core neural experiment

1 December 2026. The [16-page study](neural_project_2026-12-01.md) follows the
original project comparison on the pinned 39-currency BIS panel. Six visual
results pages lead into ten appendix pages covering methods and supporting results.

## Commands

From the repository root, with the archived observations available:

```bash
.venv/bin/python scripts/run_neural_project.py
.venv/bin/python scripts/analyze_neural_project.py
MPLBACKEND=Agg .venv/bin/python scripts/build_neural_project_report.py
```

The first command prepares inputs, calibrates hyperparameters using pre-2010
data, runs or resumes all six horizon/credit cases and checks matched predictions.
The second uses saved forecasts for subgroup, period, seed, credit and uncertainty
analysis. The third rebuilds Markdown, figures and a 16-page PDF, then renders
every page to `tmp/pdfs/neural_project_2026-12-01/` with PDFium. Report dependencies
are in the `reports` extra; the networks use NumPy and need no GPU/framework install.

```bash
.venv/bin/python -m pip install -e '.[reports]'
```

For two independent case workers, prepare once, run at most two `--case` commands
at a time, then summarize after all six finish:

```bash
.venv/bin/python scripts/run_neural_project.py --prepare
.venv/bin/python scripts/run_neural_project.py --case 1:0
.venv/bin/python scripts/run_neural_project.py --case 1:1
.venv/bin/python scripts/run_neural_project.py --case 3:0
.venv/bin/python scripts/run_neural_project.py --case 3:1
.venv/bin/python scripts/run_neural_project.py --case 12:0
.venv/bin/python scripts/run_neural_project.py --case 12:1
.venv/bin/python scripts/run_neural_project.py --summarize
```

The credit flag is `0` off / `1` on. Cases have separate directories and their
checkpoints bind the exact input, fit-code, configuration and calibration hashes.
Generation-specific payloads are written before atomically updating the marker.
A completed case is verified and reused without model fitting. Source or
configuration changes require a new output bundle. Re-run analysis and report
after any new summary because their provenance binds its exact manifest.

## What is fixed

- January 2010 evaluation start; horizons 1, 3 and 12 months.
- Pinned launch/peg masks, 36 mature training observations per currency, and
  identical credit-on/off training and scoring support.
- The original economic predictors, two missing-value and two carry indicators;
  no RFE, correlations, announcement flags, clusters or retrospective regime labels.
- Same train-fitted preprocessing for all neural architectures; currency identity
  is added only to the embedding architecture and used to route independent nets.
- Three seeds, eight tanh units, two embedding dimensions, L2 0.001 and Adam 0.01.
  Epoch counts and elastic-net penalties are selected on pre-2010 validation only.
- Fresh monthly expanding fits; the three-seed mean is the primary neural forecast.
- Direct horizon-specific AR and a Taylor-style proxy, clearly distinguished from
  iterated monthly AR and a full output-gap Taylor model.

The calibration training endpoint is December 2007. Validation origins begin
January 2008 and every validation target ends by December 2009. Neural epoch
selection minimizes currency-balanced validation MSE. Elastic-net calibration
uses mean per-currency RMSE. These objectives are recorded rather than described
as identical. No post-2010 errors select architecture, seed or stopping length.

## Checks

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg .venv/bin/python -m pytest \
  tests/test_core_backtest.py tests/test_compact_networks.py \
  tests/test_core_benchmarks.py tests/test_core_inference.py \
  tests/test_neural_analysis.py tests/test_neural_panel.py \
  tests/test_neural_dataset.py -q
```

51 focused tests passed, including numerical gradients for each network,
independent bank updates, future-data invariance, preprocessing, sample/lag rules,
calendar-aware HAC and paired relative-error accounting. This is a relevant test
suite result, not a new full-project-suite claim.

The completed run additionally verifies every required model/seed pair, exact
target values and scoring support, seed-ensemble arithmetic, mature endpoints and
credit-invariant forecasts for the four non-credit controls. All 39 currencies
appear at each horizon; the unbalanced starts and last mature targets are reported.

The primary relative error is the mean of each currency's model/RW RMSE ratio.
Pooled RMSE is exported separately. CW normal-tail values are nominal references
only for the nested OLS benchmarks; neural/elastic-net adjusted statistics are
descriptive. Twelve-month paired time-block intervals condition on saved fits.

## Local runtime

This machine reused `/private/tmp/fx-runtime-20261130` to avoid offloaded files
in the original virtual environment; no original environment files were changed.
The equivalent invocation used for each stage is:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/fx-context-mpl LOKY_MAX_CPU_COUNT=1 \
.venv/bin/python -S -u /private/tmp/fx-runtime-20261130/run.py \
scripts/run_neural_project.py --case 1:0
```

Substitute the other cases, `--summarize`, analysis or report script as needed.
These temporary paths are machine-specific. A hydrated environment can use the
normal commands above. Core versions: Python 3.15.2, NumPy 2.5.4, pandas 3.1.1,
SciPy 1.18.1 and scikit-learn 1.9.1. Full versions, raw-source hashes, case markers,
calibration records, dated preprocessing and final network parameters are in
`reports/forecasting/neural_project_2026-12-01/`.

[Frozen specification](../../config/neural_project.json) |
[Independent review](neural_project_review_2026-12-01.md) |
[Inference methods](../data/core_neural_methods_2026-12-01.md)
