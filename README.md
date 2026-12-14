# Emerging-market FX forecasting

The submission studies monthly dollar exchange rates for 39 currencies. The core backtest compares forecasts of 1-, 3-, and 12-month log FX changes with a zero-change benchmark, with and without USD credit inputs. The [claim and artifact map](docs/final_submission/REPRODUCTION.md) shows how to reproduce each retained result and which files a clean clone lacks.

## Install and smoke test

Use Python 3.15.2 for the core workflow. The pinned environment was tested on macOS arm64 with NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1 and PyArrow 26.0.1. From a fresh checkout:

```sh
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/final_submission/prompt2/core/environment.txt
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_core_backtest.py
```

The fixture-based smoke test needs no external data. The core pin file covers the commands below. Other workflows use the environments in their runbooks.

## Obtain the archived inputs

Ask the core owner for authorized access to the **October 8, 2026 BIS observations**, the **December 1 core prediction bundle** and the **saved six-case reference CSV**. A clean clone contains the code, configuration and hashes. These inputs and result files are supplied separately through the authorized channel. The [artifact inventory](docs/final_submission/REPRODUCTION.md#files-to-obtain-outside-git) records exact filenames, owners, hashes and access gaps. Current provider exports may contain revisions.

Stage the verified BIS file at `data/ingested/observations.parquet`. Keep the archived prediction bundle and saved CSV outside the checkout that will generate outputs. Check inputs before running:

```sh
shasum -a 256 data/ingested/observations.parquet
```

The expected hash is `91b8d8bb6f246ace06ad1504aa975dfa11ea3faab3a58ee237b1fd452be2f45e`.

## Rebuild the six-case table from cached predictions

Set `cache` to the complete archived core bundle and `reference` to the saved CSV. Check their hashes against the inventory. Run this in a fresh checkout with the pinned BIS file staged:

```sh
cache=/absolute/path/to/archived/core-bundle
reference=/absolute/path/to/saved/headline_six_cases.csv
out=$(mktemp -d)
python scripts/run_neural_project.py --prepare
python docs/final_submission/prompt2/core/rescore.py "$PWD" "$cache" "$out"
diff -u "$reference" "$out/headline_six_cases.csv"
```

Preparation rebuilds scoring inputs from BIS. The audit validates cached forecasts and recomputes 48 scores for eight models across six cases. The table reports excess RMSE in percent, averaging currency-level RMSE ratios to no change. Zero is the no-change benchmark. The audit writes the table, coverage and comparisons under `$out`. These commands use saved fits.

## Full six-case refit for C1

In another fresh checkout, stage **only the pinned BIS file** and use the same environment. Start with an empty core output path so the runner performs calibration and all six fits, covering `1:0`, `1:1`, `3:0`, `3:1`, `12:0` and `12:1` in horizon/credit order:

```sh
test ! -e reports/forecasting/neural_project_2026-12-01 &&
  python scripts/run_neural_project.py
```

The runner writes new predictions, case manifests and a summary at the standard path. Follow the [refit comparison](docs/final_submission/REPRODUCTION.md#compare-a-fresh-core-refit) to check forecast keys, actuals and all 48 scores against the saved reference. Keep the cache and refit audit results separate. [Core runbook](docs/reports/neural_project_reproduction.md)

## Other workflows

| Study | Entry point and scope |
| --- | --- |
| Depth, if retained | [`run_deep_neural.py`](scripts/run_deep_neural.py) uses the matched core artifacts. Follow the frozen calibration and six-case procedure for the historical development comparison. [Depth runbook](docs/reports/deep_neural_reproduction.md) |
| Fed and politics | [`run_us_politics.py`](scripts/run_us_politics.py) uses the pinned BIS data and dated uncertainty workbooks. [December-input workflow](docs/final_submission/REPRODUCTION.md#feed-the-fed-runner-the-pinned-december-inputs) · [Study guide](docs/us_politics/README.md) |
| Exploratory clustering | [`3mo_fx_results.ipynb`](notebooks/3mo_fx_results.ipynb) contains the saved rolling-window analysis. The historical external inputs and forecast export still need recovery for a forecast-level reproduction. [Notebook run record](docs/final_submission/prompt2/nicole/lane.md) |

See the [project reference](docs/PROJECT_REFERENCE.md) for data definitions, methods, repository layout and earlier workflows.
