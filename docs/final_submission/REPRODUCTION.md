# Submission evidence and input inventory

Start with the [README](../../README.md). The [six-case verification record](refit-check.txt) gives the earlier fresh refit and comparison hashes. Commands below assume a checkout root. The study runners and configs match the Prompt 2 revision `27149c1`.

## Claim-to-command map

These are the retained tables and methods checks for Prompt 5. No figures from earlier reports are selected. A plot of these results should use the indicated columns and record its rendering command and output when added. Do not rank the studies together. Paths in the table use `$out = output/submission/rescore`, `$audit = output/submission/refit` and `$fed = output/submission/fed`.

| Exhibit and owner | Command and inputs | Generated evidence | Acceptance check |
| --- | --- | --- | --- |
| Core methods and sample · Alexandre | README steps 1–3 or the [fresh refit](#compare-a-fresh-core-refit). October BIS, [sample](../../config/research_sample.json), [core settings](../../config/neural_project.json). | Under `reports/forecasting/neural_project_2026-12-01/` inspect `prepared.json`, `inputs.parquet`, `scored_support.csv` and each case's `fits.json`. Audit outputs include `case_support.csv` and `calibration_checks.csv`. | 15,288 currency-month rows before eligibility. Training ends Dec 2007 for calibration, validation targets by Dec 2009. Monthly evaluation from Jan 2010, 39 currencies. At 1/3/12 months respectively, 199/197/188 origins through Jul 2026/May 2026/Aug 2025 and 7,715/7,633/7,260 scored rows per model in each credit mode. |
| C1 · core six-case table · Alexandre | Same commands. Step 3 requires the December 1 archive. Step 4 fits from BIS alone. | `$out/headline_six_cases.csv` from cache or `$audit/headline_six_cases.csv` from refit. Use `headline_long.csv` for model names, counts and `extra_rmse_pct`. | 48 scores. No change has zero excess RMSE, all alternatives positive. Lowest neural excess in off/on order is +1.551/+1.772%, +1.442/+2.439%, +5.923/+3.604%. Check the headline digest below. |
| N2 · cluster timing · Nicole | [Assignment audit](#clustering-and-depth) on October BIS, sample, cluster settings and notebook. | `output/submission/clusters/cluster-provenance.json`, notebook cells 28–29 (zero-based). | 39 matching assignments. The fit includes the first test period. |
| Policy methods and sample · Nicolas | [Fed commands](#fed-and-politics) including `sample_coverage.py` on BIS and the December inputs. | `$fed/sample_coverage.csv`, `$fed/model_dimensions.csv` | Filter to 3 months and 34 scored currencies. Early 2,350 rows, 72 origins. Later 6,679 rows, 197 origins. Credit-on Ridge, stance and interactions use 63/65/71 columns. Credit off drops four. |
| F1 · plain Fed stance · Nicolas | Same full Fed command, original and wide grids. | `$fed/fed_confirmation/summary.csv` (3m, confirmation, 34 currencies), `fed_confirmation/verdict.json` and `interactions_timing/timing.csv` (3m, with lags, Fed stance) under `$fed`. | Early original −8.932 pp, raw p = 0.902, verdict NOT CONFIRMED. Early wide −1.163 pp. Later wide +3.202 pp, raw p = 0.00335. |
| F2 · Fed interactions · Nicolas | Same full Fed command, wide grid and three-block Holm adjustment. | `$fed/interactions_timing/interactions.csv`, row `Fed stance + interactions`. | Early +0.456 pp, raw p = 0.201. Later +4.540 pp, Holm p = 0.00151. The early sign is weak and sensitive to the BRL correction. |

The core predicts one cumulative log change in percent per eligible currency and origin. Positive means local depreciation. The [backtest](../../src/fx_forecasting/evaluation/backtest.py) uses trailing FX changes and volatility, REER gap, rate and inflation differentials, broad USD change and optionally USD credit stock and growth. Each fit has 12 or 14 columns including four missingness/carry flags. Shared, embedding and currency-specific networks have eight tanh units and a linear output. The embedding adds two coordinates. Seeds 0, 1 and 2 are averaged. Only the primary rows (`seed=-1`, `group=all`) enter the equal-currency comparison. The BIS series are revised histories.

## Files to obtain outside Git

The [ignore rules](../../.gitignore) exclude CSV, Parquet, workbooks, logs, ingested data and **all of `reports/forecasting/`**, including JSON manifests. Historical handoffs identify local outputs. Their presence on one machine gives no access in a clone. Keep provider files, predictions and numeric references out of Git. No shared location or redistribution approval is established here. Request access from the owner under provider and course terms. Stop at a hash mismatch and obtain the pinned version.

- **Alexandre** supplies the October 8, 2026 [BIS observations](prompt2/core/bis_snapshot.json) as `$archive/observations.parquet`. The launcher checks the hash before and after staging. No other BIS file is required to run the retained studies.
- **Alexandre** supplies the read-only cache as `$archive/neural_project_2026-12-01/`. Copy `manifest.json`, `prepared.json`, `{inputs,fx_masked,predictions,primary_predictions}.parquet`, `{scored_support,coverage,summary}.csv` and all six complete `h{1,3,12}_credit{0,1}/` directories including checkpoints and parameters. The [hash inventory](prompt2/core/verified_hashes.json) lists individual payloads and the checkout files used to verify them. The archived manifest digest begins `9bba4d755373`. The rescore compares the entire audited inventory and checks the Prompt 2 headline digest, so no separate ignored reference CSV is needed.
- **Nicolas** can supply the exact [December 8 EPU and GPR workbooks](prompt2/nicolas/inputs-external.json) if the official downloads below change. Put both workbooks next to `observations.parquet` in the archive for the Fed command. Both series run through November 2026. October workbooks remain unidentified.

### Raw BIS alternative

With authorized copies of the five CSVs listed in the BIS snapshot, place them at the listed `data/raw/WS_*.csv` paths in a separate clean checkout. Use Python 3.13.5 with NumPy 1.26.4, pandas 2.2.3 and PyArrow 19.0.0 for ingestion. These were the installed versions used for this check.

```sh
export PYTHONPATH="$PWD/src"
python - <<'PY'
import hashlib, json
from pathlib import Path
for item in json.loads(Path("docs/final_submission/prompt2/core/bis_snapshot.json").read_text())["sources"].values():
    if hashlib.sha256(Path(item["file"]).read_bytes()).hexdigest() != item["sha256"]:
        raise SystemExit("Wrong vintage: " + item["file"])
PY
python scripts/process_data.py
shasum -a 256 data/ingested/*.parquet
```

Compare both outputs to `outputs` in the snapshot. Use the verified observations in README step 2. A current BIS export can be revised. Even identical CSVs produced different Parquet bytes under the core environment. The cache checks the original file bytes.

## Core commands and outputs

Use the [launcher](../../scripts/submission.py) from the README. It runs the original scripts under the active Python interpreter, sets `PYTHONPATH` to the checkout's `src/`, enables assertions and limits numerical libraries to one thread. It verifies source and archive files against the tracked hashes for cache checks. Each execution command stages a byte-checked copy of BIS in `data/ingested/` and leaves any conflicting file untouched. Start in a new checkout for a repeat run. A failed run can leave partial output. Require a successful exit and all checks before using results.

- `python scripts/submission.py verify "$archive"` is read-only. It checks the BIS file, the source and configuration files and all listed core payloads, including the six case markers. It needs no third-party libraries.
- `python scripts/submission.py prepare "$archive"` runs `scripts/run_neural_project.py --prepare` and checks the four prepared file hashes. This optional step needs only BIS. The rescore already includes it.
- `python scripts/submission.py rescore "$archive"` prepares and runs [rescore.py](prompt2/core/rescore.py) on the original bundle. The audit checks support, reconstructed targets, calibration and training cutoffs, seed means, matched credit pairs and equal-currency scoring. It verifies the inventory and the exact headline SHA-256 `04286c94c116f2d86ab51d82f1da6720b020dadf1faf81590f8011e5f255e6f5`.

## Compare a fresh core refit

Run `python scripts/submission.py refit "$archive"` in a fresh checkout. It requires an absent `reports/forecasting/neural_project_2026-12-01/` before launching [the unchanged runner](../../scripts/run_neural_project.py) without options. Confirm six calibrations, six completions, no reuse and a summary. The launcher audits the newly fitted predictions with the same scorer and checks the historical headline digest. A zero delta from the scorer alone compares the new predictions with their own summary.

With the December bundle present, the [comparison](compare_refit.py) also checks 768,672 unique keys and exact actuals against the archive, rejects reused case markers, reports maximum forecast drift, writes all 48 changes to `output/submission/refit/refit_deltas.csv` and checks an absolute tolerance of 1e−10 percentage points and six strict wins. The final digest check still requires exact headline bytes. With BIS alone the forecast comparison is explicitly skipped. To compare later from the same checkout, use

```sh
python docs/final_submission/compare_refit.py "$archive/neural_project_2026-12-01" \
  reports/forecasting/neural_project_2026-12-01 output/submission/refit
```

## Fed and politics

Use a separate fresh checkout with Python 3.14.3 and [Fed pins](../../requirements/fed.txt). Set `archive` to the directory with the pinned BIS file and both workbooks. If permitted, obtain missing files from the [official sources](prompt2/nicolas/inputs-external.json). Skip these downloads for files you already have.

```sh
curl -fL -o "$archive/US_Policy_Uncertainty_Data.xlsx" https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx
curl -fL -o "$archive/data_gpr_export.xls" https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls
```

```sh
python3.14 -m venv .venv-fed
. .venv-fed/bin/activate
python -m pip install -r requirements/fed.txt
python -m pip check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_us_politics.py
python scripts/submission.py fed "$archive"
```

Expect 17 tests. The command checks the December workbook hashes and converted series, runs [conversion](prompt2/nicolas/convert_downloaded_indices.py), [feature construction](../../scripts/build_us_political_features.py), [sample checks](prompt2/nicolas/sample_coverage.py) and `scripts/run_us_politics.py fed_confirmation interactions_timing --workers 6`. It checks the [features](prompt2/nicolas/feature-sha256.txt) and [outputs](fed-results.sha256).

Expect four feature and six result hash matches on the tested setup. The [configuration](../../config/us_politics.json) uses annual pooled Ridge refits and 100 placebo draws for confirmation. Report the change in pooled three-month R² versus zero, in percentage points relative to `A_existing`. The early check (Jan 2004–Dec 2009) excludes credit and uses 24 validation months. The development period (Jan 2010–May 2026) includes credit and uses 36. The later result informed model design.

The [plain stance protocol](../us_politics/fed_stance_confirmation_protocol.md) failed its early check. The [interaction rule](../us_politics/interactions_timing_protocol.md) requires a positive early sign and a positive, Holm-significant later gain. It passes on December inputs. The early gain alone is inconclusive. Use the corrected BRL treatment (exclude pre-launch rates before computing the slope) and leave the order of interaction design versus inspection of early plain-stance results open. Stance uses BIS, but the Holm family includes the two external indices. The frozen screen (F3) is design history only.

## Clustering and depth

Use `python scripts/submission.py clusters "$archive"` in the core environment with pinned BIS. The [membership audit](prompt2/nicole/check_cluster_provenance.py) reconstructs fixed lists using the [clustering settings](../../config/clustering_handoff.json) and [original notebook](../../notebooks/3mo_fx_results.ipynb), then checks the [recorded assignments](prompt2/nicole/cluster-provenance.json).

The Jan 2011–Dec 2019 cluster fit overlaps the Jan 2018–Dec 2019 first test window. Keep this retrospective analysis exploratory. Cell 47 averages currency-level medians of rolling-window R² on clipped, scaled targets. Exclude N1 until Nicole provides the keyed forecast export and input provenance, including window IDs, scales and historical provider responses.

Depth (D1) remains a qualitative historical follow-up. The [frozen config](../../config/deep_neural.json) is included for reference. The full research repository preserves the original depth runner and procedure. The matching original core manifest and the entire `reports/forecasting/deep_neural_2026-12-01/` bundle are local. A new core manifest changes the depth fingerprint. Omit depth counts and rankings unless Alexandre preserves both original bundles with authorized access and verifies the six-case depth workflow. The evaluation period had already informed development.
