# Emerging-market FX forecasting

**No change led all six cases** in the 39-currency backtest. We forecast cumulative log changes in local currency per USD at 1, 3 and 12 months, each with USD credit off and on. The [evidence map](docs/final_submission/REPRODUCTION.md) traces the tables and separates the other studies.

## 1. Install and smoke test

From a fresh checkout root in a POSIX shell, use Python 3.15.2. The pinned CPU setup was tested on macOS arm64. Run each block in order and stop on errors. Keep Python assertions enabled.

```sh
python3.15 -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/final_submission/prompt2/core/environment.txt
python -m pip check
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_core_backtest.py
```

Expect **4 passed** without external files. The root `requirements.txt` covers the broader development project.

## 2. Stage permitted inputs

Ask Alexandre for approved private access to the October 8, 2026 BIS `observations.parquet` and, for the cache check, the December 1 core bundle. [Access, hashes and raw CSV alternative](docs/final_submission/REPRODUCTION.md#files-to-obtain-outside-git). Git omits the data, CSVs and `reports/forecasting/`. Keep the archive outside the checkout. Replace the example path with its location.

```sh
archive=/absolute/path/to/approved-archive
mkdir -p data/ingested
cp "$archive/observations.parquet" data/ingested/
echo '91b8d8bb6f246ace06ad1504aa975dfa11ea3faab3a58ee237b1fd452be2f45e  data/ingested/observations.parquet' | shasum -a 256 -c -
```

Proceed only on `OK`. Use `sha256sum` in place of `shasum -a 256` if needed.

## 3. Rescore the six saved cases

Set `cache` to the archived directory containing `manifest.json` and all six case folders. This rebuilds scoring inputs and audits saved forecasts. It trains no models.

```sh
cache="$archive/neural_project_2026-12-01"
out=$(mktemp -d)
echo "$out"
python scripts/run_neural_project.py --prepare
python docs/final_submission/prompt2/core/rescore.py "$PWD" "$cache" "$out"
cmp docs/final_submission/prompt2/core/verified_hashes.json "$out/verified_hashes.json"
echo "04286c94c116f2d86ab51d82f1da6720b020dadf1faf81590f8011e5f255e6f5  $out/headline_six_cases.csv" | shasum -a 256 -c -
```

Expect 768,672 forecasts, 361,728 primary rows, zero headline delta, silent `cmp` and `OK`. The CSV has 6 cases × 8 models. For each currency, divide model RMSE by no-change RMSE. Each cell reports `100 × (mean of the 39 ratios − 1)` in percent. Lower is better. Only `random_walk` scores zero in every row.

## 4. Full refit in a separate checkout

Repeat steps 1–2 with only the BIS file staged. Skip step 3. The runner resumes existing cases, so start with an absent output directory. Expect six calibrations, six completions and a summary.

```sh
refit="$PWD/reports/forecasting/neural_project_2026-12-01"
test ! -e "$refit" && python scripts/run_neural_project.py
```

[Audit the refit](docs/final_submission/REPRODUCTION.md#compare-a-fresh-core-refit) against the archived keys, actuals and all 48 scores. See the [verification record](docs/final_submission/PROMPT_4_HANDOFF.md) for runtimes and differences.

[Separate Fed study](docs/final_submission/REPRODUCTION.md#fed-and-politics) · [Exploratory clustering](docs/final_submission/REPRODUCTION.md#clustering-and-depth) · [Earlier experiments and developer reference](docs/PROJECT_REFERENCE.md)
