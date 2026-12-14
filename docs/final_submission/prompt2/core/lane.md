# Prompt 2 core neural handoff

> Historical record. Local paths, logs and commands describe the original run. Use the [current workflow](../../REPRODUCTION.md) for a new checkout.

8 December 2026 · `27149c1e63d236a13f614b2eccb94692b57ba5e3` · core owner

The six-case headline passed **cached verification**. All 48 full-panel model scores matched the saved per-model, per-case summary exactly on the headline metric. The zero-change random walk led every case. The focused tests and input build passed in a fresh environment. Model fitting was outside this run's scope.

## Data and model workflow

| Stage | Core specification |
| --- | --- |
| Observations | Official BIS bulk snapshots downloaded 8 October 2026. The canonical Parquet contains 170,722 selected native observations across 445 series. Monthly reference dates cover January 1994–August 2026. Quarterly credit covers 2000Q1–2026Q2. The panel applies launch, peg and missing-value rules, yielding 39 currencies (16 advanced and 23 emerging/developing) and a 392-month calendar. |
| Model inputs | Seven local features plus the BIS broad U.S. nominal effective exchange-rate change. The credit-on specification adds the lagged USD credit log stock and year-on-year growth. Training-only preprocessing adds two missingness flags and two carry flags, giving 12 columns off or 14 on for the pooled elastic net and neural numeric design. The embedding adds two learned currency coordinates, giving 14 or 16 hidden-layer inputs. Each dated training set has shape `(N, F)`, where `N` is the mature currency-month support at that origin and `F` is the relevant input count. |
| Model fits represented by the cache | Shared, currency-embedding and independent per-currency networks each have eight tanh hidden units and a linear scalar output. Deterministic full-batch Adam uses seeds 0, 1 and 2, learning rate 0.01, L2 0.001 and clipping norm 5. The ensemble averages the three forecasts. Other models are pooled elastic net, per-currency direct AR, per-currency Taylor proxy, per-currency mature historical mean and no change. |
| Targets and evaluation | The target is `100 × [ln(FX at origin+h) − ln(FX at origin)]`, with FX in local currency units per USD. A positive value is depreciation. Each horizon produces one output per supported origin and currency. Calibration training targets end by December 2007. Validation starts January 2008 with outcomes ending by December 2009. Monthly expanding evaluation begins in January 2010, uses training targets maturing by each origin, and requires 36 eligible observations per training currency. Both credit modes use the same support. |
| Headline | The benchmark forecasts zero log change at each origin. For each model and case, divide model RMSE by no-change RMSE within each currency, average the 39 ratios equally, then report `100 × (average − 1)`. |

[BIS provenance and download hashes](bis_snapshot.json) · [Core runbook](../../../reports/neural_project_reproduction.md) · [Frozen specification](../../../../config/neural_project.json)

The verification used the local canonical BIS snapshot with SHA-256 `91b8d8bb6f246ace06ad1504aa975dfa11ea3faab3a58ee237b1fd452be2f45e` and the 1 December core forecast cache with combined predictions SHA-256 `b9c642b16390c43f18ad64a5d90d4faf15f34dda0d600c79171b4ce06bc7f8e0`. The input is a revised historical snapshot. Source URLs and the original raw hashes are recorded in the ingestion manifest. This run verified the canonical bytes and used them locally. Raw-source re-ingestion and permission to redistribute the data were outside this run's scope. [Verified hashes](verified_hashes.json)

## Verified artifacts and commands

All commands used a macOS 26.6.2 arm64 host and private source from `git archive 27149c1`. An offline Python 3.15.2 venv used locally cached wheels, including NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, PyArrow 26.0.1 and pytest 9.2.0. The full installed package list includes transitive dependencies. Setup recovered the named wheels from ZIP payloads in the local pip HTTP cache. [Environment](environment.txt) · Successful installation log (local `venv-install-retry.log`)

```bash
# Run from the shared repo root only to read the revision and archived inputs.
ROOT="$PWD"
RUN=/private/tmp/fx-prompt2-core.tLd26D
CHECKOUT="$RUN/checkout"
PYTHON="$RUN/venv/bin/python"
OUT="$ROOT/docs/final_submission/prompt2/core"
BUNDLE=reports/forecasting/neural_project_2026-12-01
mkdir -p "$CHECKOUT/data/ingested"
git archive 27149c1 | tar -x -C "$CHECKOUT"
cp "$ROOT/data/ingested/observations.parquet" "$CHECKOUT/data/ingested/"
/opt/homebrew/bin/python3.15 -m venv "$RUN/venv"
PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 "$PYTHON" -m pip install \
  --no-index --find-links "$RUN/wheels" numpy==2.5.4 pandas==3.1.1 \
  scipy==1.18.1 scikit-learn==1.9.1 pyarrow==26.0.1 pytest==9.2.0
"$PYTHON" -m pip freeze --all
cd "$CHECKOUT"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg "$PYTHON" -m pytest \
  tests/test_core_backtest.py tests/test_compact_networks.py tests/test_core_benchmarks.py \
  tests/test_core_inference.py tests/test_neural_analysis.py tests/test_neural_panel.py \
  tests/test_neural_dataset.py -q
"$PYTHON" scripts/run_neural_project.py --prepare
shasum -a 256 "$BUNDLE/"{coverage.csv,fx_masked.parquet,inputs.parquet,scored_support.csv}
PYTHONPATH="$CHECKOUT/src" "$PYTHON" -u "$OUT/rescore.py" \
  "$CHECKOUT" "$ROOT/$BUNDLE" "$OUT"
```

| Result | Status | Runtime and evidence |
| --- | --- | --- |
| Focused suite | **Fresh reproduction** | 51 tests passed in 130.13 s, 130.96 s wall. Test log (local `pytest.log`) |
| Preparation and support | **Fresh reproduction** | 143.82 s wall including startup. The input table (15,288 currency-month rows), masked FX, coverage and scored support were byte-identical to the saved files. The regenerated output is in `/private/tmp/fx-prompt2-core.tLd26D/checkout/reports/forecasting/neural_project_2026-12-01/`. Preparation log (local `prepare.log`) · [Hashes](verified_hashes.json) |
| Headline table and matched forecasts | **Cached verification** | 24.379 s wall for the expanded audit including case artifacts. Verified 768,672 forecast rows including seeds and 361,728 primary rows. Every `(origin, currency, horizon, credit, model, seed)` key is unique. Actuals match the prepared target exactly and independently reconstruct from the two masked FX levels. Each model and seed has exactly the expected support. The credit-invariant control forecasts agree and each neural ensemble equals its seed mean. The independent RMSE calculation differs by at most `4.44e-16`. The maximum difference from the saved headline ratios is 0. Six cases (local `headline_six_cases.csv`) · Long results (local `headline_long.csv`) · Saved comparison (local `saved_comparison.csv`) · Counts and dates (local `case_support.csv`) · Rescore log (local `rescore.log`) |
| Stock summary, per-case checkpoint and timing payloads | **Cached verification** | `scripts/run_neural_project.py --summarize` completed in 65.03 s wall. All six completion markers and their payloads matched their recorded hashes. All 1,168 dated fits had training endpoints at or before their origins. Every case's calibration fit and validation endpoints ended in December 2007 and December 2009 respectively. The stock combined forecasts, primary forecasts, summary and currency scores were byte-identical to the originals. The Clark–West CSVs matched to `1e-12`; maximum numeric differences were `5.68e-14` and `1.14e-13`, respectively. Calibration and selected parameters (local `calibration_checks.csv`) · [Stock outputs comparison](stock_output_comparison.json) · Successful stock summary (local `stock-summary-hydrated.log`) |

The stock summary used a second archive at `$RUN/stock-checkout` with copies of the pinned observations, prepared marker, input table and scored support. Its case directories linked to the original bundle for reads. Aggregate writes went to that archive's `$BUNDLE`. From the second archive, with the same thread limits, the successful command was `"$PYTHON" scripts/run_neural_project.py --summarize`. A diagnostic attempt timed out at the first case-payload hash on `h1_credit0/calibration.json` (`run_neural_project.py:193`). The file was locally marked `dataless`; the read exceeded the 20 s deadline before the files hydrated. The warmed diagnostic ran for 23.153 s. The direct retry after hydration succeeded. First cold attempt (local `stock-summary-cold.log`) · Timed cache read (local `stock-summary.log`) · [Diagnostic wrapper](run_stock_summary.py)

An initial offline Conda attempt failed during package-cache setup, then rolled back because the sandbox denied its environment registration file. An Anaconda fallback with PyArrow 19.0.0 could open metadata but failed when reading Arrow 26 data with `Repetition level histogram size mismatch`. The first offline pip resolve lacked the cached Narwhals dependency. The successful venv included it. The first rescore attempt ran before preparation finished and failed at the pending `scored_support.csv`; the retry ran after preparation completed. Pandas 3.1.1 emitted a deprecation warning for explicitly round-tripping saved CSV floats. Conda log (local `conda-install.log`) · Initial pip log (local `venv-install.log`) · Early rescore log (local `rescore-early.log`)

## Six-case headline

Numbers are percent extra RMSE relative to no change. All cases cover 39 currencies. The origin counts shown include each month once. The observations column counts scored currency-months for one model and seed. Every case starts with January 2010 origins and the last evaluated target ends in August 2026.

| Horizon | Credit | Last origin | Months | Observations | No change | Best other model | Extra RMSE | Best neural architecture | Extra RMSE |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: |
| 1m | Off | 2026-07 | 199 | 7,715 | 0.0000% | Currency mean | +0.2048% | Embedding | +1.5510% |
| 1m | On | 2026-07 | 199 | 7,715 | 0.0000% | Currency mean | +0.2048% | Embedding | +1.7719% |
| 3m | Off | 2026-05 | 197 | 7,633 | 0.0000% | Elastic net | +0.4092% | Embedding | +1.4416% |
| 3m | On | 2026-05 | 197 | 7,633 | 0.0000% | Elastic net | +0.5837% | Shared | +2.4385% |
| 12m | Off | 2025-08 | 188 | 7,260 | 0.0000% | Elastic net | +3.2319% | Embedding | +5.9233% |
| 12m | On | 2025-08 | 188 | 7,260 | 0.0000% | Elastic net | +1.7859% | Shared | +3.6041% |

The saved report draws these scores from the full-panel primary rows of the bundle summary. Its page 1 best-network figure selects the lowest-error neural architecture within each case for display, and its page 12 panel shows all eight models. The table above makes the same historical neural selection for display. [Saved report](../../../reports/neural_project_2026-12-01.md) · Full six-case scores (local `headline_six_cases.csv`)
