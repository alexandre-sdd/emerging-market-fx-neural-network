# Emerging-market FX forecasting

No change led all six cases in our 39-currency backtest. We forecast cumulative log changes in local currency per USD over 1, 3 and 12 months, each with USD credit off and on. [Evidence, input hashes and study-specific checks](docs/final_submission/REPRODUCTION.md)

## 1. Install and smoke test

Start at the root of a fresh clone or extracted source ZIP. Use Python 3.15.2 for the core workflow. We tested on macOS arm64 with CPU only. Run the blocks in the same shell and stop on errors.

```sh
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/submission.py smoke
```

Expect **4 passed** without external data. The launcher sets the package path and thread limits.

## 2. Obtain the inputs

Ask Alexandre for approved access to the [October 8 BIS snapshot and December 1 forecast archive](docs/final_submission/REPRODUCTION.md#files-to-obtain-outside-git). Git and the source ZIP omit these files. Set the path to a separate directory containing `observations.parquet` and `neural_project_2026-12-01/`.

```sh
archive=/absolute/path/to/approved-archive
python scripts/submission.py verify "$archive"
```

This checks the inputs without writing to the checkout. With BIS alone, skip verification of the archive and go directly to step 4.

## 3. Rescore saved predictions

```sh
python scripts/submission.py rescore "$archive"
```

This rebuilds the scoring inputs and checks 768,672 saved forecasts including 361,728 primary rows. No models are trained. Open `output/submission/rescore/headline_six_cases.csv`. All 48 scores should match the archived table exactly.

For each currency, divide model RMSE by no-change RMSE. Each cell shows `100 × (mean of the 39 ratios − 1)` in percent. Lower is better. Only `random_walk` scores zero in every row.

## 4. Full refit in a separate checkout

Repeat step 1 and set `archive` as above. Skip step 3. The fit requires only the pinned BIS file. Include the archived bundle to compare forecast keys, targets and scores automatically.

```sh
python scripts/submission.py refit "$archive"
```

Expect six calibrations and six completions. [Check the fresh run](docs/final_submission/REPRODUCTION.md#compare-a-fresh-core-refit) in `output/submission/refit/`. The launcher refuses to resume an existing core output directory.

## Other workflows

- [Nicole’s exploratory cluster timing check](docs/final_submission/REPRODUCTION.md#clustering-and-depth) uses the core environment.
- [Nicolas’s Fed and politics study](docs/final_submission/REPRODUCTION.md#fed-and-politics) uses Python 3.14.3, separate pins and two dated workbooks. Its pooled R² gains have a different benchmark and sample.
- Nicolas’s country-level follow-ups: [geopolitical risk](docs/country_risk/README.md) and [national elections](docs/elections/README.md). Neither improves the 3-month forecasts. They are in the full repository only, not in the ZIP.

In the full repository, `docs/history/README.md` indexes earlier experiments and `python scripts/package_submission.py` builds a local source ZIP from the current commit. The ZIP contains the retained workflows and the original package source. It excludes the development archive, local inputs and generated runs.
