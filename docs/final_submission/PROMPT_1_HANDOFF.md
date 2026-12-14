# Prompt 1 integration handoff

December 8, 2026 · Integration owner

Local branch `codex/final-integration` ends at `27149c1e63d236a13f614b2eccb94692b57ba5e3`. The live remote integration tip at verification matched the original local tip `f38ef75dcd86265cdabb2deacdbc298bd1fdec12`. Live remote `main` was `b4875cfcefc9384fbb46c0fb76f490bb56ab82a9`. The other four advertised branch tips were already ancestors of the original integration tip. No push or upload was performed.

The merge preserves Nicole Leffler's exact commit as its second parent. The diff from the original integration tip adds only `notebooks/3mo_fx_results.ipynb`. The notebook blob at both revisions is `a7acdbec541f92816e0e74fc910d34bd33154340`. The original brief and prompts were local untracked files.

## Verification

- `git diff --check HEAD^1 HEAD` passed. Notebook schema validation via `nbformat.validate` passed for all 59 cells.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 LOKY_MAX_CPU_COUNT=1 /private/tmp/fx-integration-f38ef75/venv/bin/python -m pytest -p no:cacheprovider -q` passed 226 tests on Python 3.14.3 in 21.26 seconds. One warning concerned optional HDF5 support in tslearn. The repository's Python 3.15 environment stalled during startup with offloaded package files.
- The core runner's `prepare` function ran with the local ingested BIS data and a fresh temporary output directory. The 39-currency coverage and scoring support matched the saved files byte for byte. Core manifest output, source/input, and case-manifest hashes matched. The production `summarize_core` function reproduced 144 saved mean currency-relative RMSE rows from cached primary predictions within absolute tolerance 1e-10.
- The depth bundle's six output hashes, eight source hashes, and six case-manifest hashes matched.
- `PYTHONPATH=src python scripts/run_us_politics.py frozen_screen --quick --workers 1 --output-dir /private/tmp/fx-final-integration-fed-27149c1` reached study input loading and stopped at missing `data/external/us_political_features.csv`.

## Remaining work

- **Nicole / clustering.** Pin the BIS and external market, macro, and geopolitical snapshots and provide a compatible environment with `torch`, `yfinance`, and `xgboost`. Execute the notebook, verify cluster and feature-selection timing, and export predictions with window IDs so the random-walk comparison can be reproduced. The saved scores have yet to be reproduced.
- **Nicolas / Fed and politics.** Supply the dated EPU and GPR inputs, rebuild the feature tables with `scripts/build_us_political_features.py`, and rerun the smoke check and agreed configurations.
- **Core and depth owners.** Refit the agreed cases from the pinned inputs in a clean checkout and verify the resulting predictions and report tables. This handoff covers input preparation, cached scoring, and manifest verification.
