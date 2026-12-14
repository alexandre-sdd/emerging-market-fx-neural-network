# Submission evidence and input inventory

Start with the [README](../../README.md). The [December 14 verification record](PROMPT_4_HANDOFF.md) separates Prompt 4 from the subsequent clean runs. Commands below assume a checkout root. The study code and configs match the Prompt 2 revision `27149c1`.

## Claim-to-command map

These are the retained tables and methods checks for Prompt 5. No figures from earlier reports are selected. A plot of these results should use the indicated columns and record its rendering command and output when added. Do not rank the studies together.

| Exhibit and owner | Command and inputs | Generated evidence | Acceptance check |
| --- | --- | --- | --- |
| Core methods and sample · Alexandre | README steps 1–3 or 1, 2 and 4 plus the [refit audit](#compare-a-fresh-core-refit). October BIS, [sample](../../config/research_sample.json), [core settings](../../config/neural_project.json). | Under `reports/forecasting/neural_project_2026-12-01/` inspect `prepared.json`, `inputs.parquet`, `scored_support.csv` and each case's `fits.json`. Audit outputs include `case_support.csv` and `calibration_checks.csv`. | 15,288 currency-month rows before eligibility. Training ends Dec 2007 for calibration, validation targets by Dec 2009. Monthly evaluation from Jan 2010, 39 currencies. At 1/3/12 months respectively, 199/197/188 origins through Jul 2026/May 2026/Aug 2025 and 7,715/7,633/7,260 scored rows per model in each credit mode. |
| C1 · core six-case table · Alexandre | Same commands. Step 3 requires the December 1 archive. Step 4 fits from BIS alone. | `$out/headline_six_cases.csv` from cache or `$audit/headline_six_cases.csv` from refit. Use `headline_long.csv` for model names, counts and `extra_rmse_pct`. | 48 scores. No change has zero excess RMSE, all alternatives positive. Lowest neural excess in off/on order is +1.551/+1.772%, +1.442/+2.439%, +5.923/+3.604%. Check the [saved rounding](prompt2/core/lane.md#six-case-headline) and the README digest. |
| N2 · cluster timing · Nicole | [Assignment audit](#clustering-and-depth) on October BIS, sample, cluster settings and notebook. | `$out/cluster-provenance.json`, notebook cells 28–29 (zero-based). | 39 matching assignments. The fit includes the first test period. |
| Policy methods and sample · Nicolas | [Fed commands](#fed-and-politics) including `sample_coverage.py` on BIS and the December inputs. | `$fed/sample_coverage.csv`, `$fed/model_dimensions.csv` | Filter to 3 months and 34 scored currencies. Early 2,350 rows, 72 origins. Later 6,679 rows, 197 origins. Credit-on Ridge, stance and interactions use 63/65/71 columns. Credit off drops four. |
| F1 · plain Fed stance · Nicolas | Same full Fed command, original and wide grids. | `$fed/fed_confirmation/summary.csv` (3m, confirmation, 34 currencies), `fed_confirmation/verdict.json` and `interactions_timing/timing.csv` (3m, with lags, Fed stance) under `$fed`. | Early original −8.932 pp, raw p = 0.902, verdict NOT CONFIRMED. Early wide −1.163 pp. Later wide +3.202 pp, raw p = 0.00335. |
| F2 · Fed interactions · Nicolas | Same full Fed command, wide grid and three-block Holm adjustment. | `$fed/interactions_timing/interactions.csv`, row `Fed stance + interactions`. | Early +0.456 pp, raw p = 0.201. Later +4.540 pp, Holm p = 0.00151. The early sign is weak and sensitive to the BRL correction. |

The core predicts one cumulative log change in percent per eligible currency and origin. Positive means local depreciation. The [backtest](../../src/fx_forecasting/evaluation/backtest.py) uses trailing FX changes and volatility, REER gap, rate and inflation differentials, broad USD change and optionally USD credit stock and growth. Each fit has 12 or 14 columns including four missingness/carry flags. Shared, embedding and currency-specific networks have eight tanh units and a linear output. The embedding adds two coordinates. Seeds 0, 1 and 2 are averaged. Only the primary rows (`seed=-1`, `group=all`) enter the equal-currency comparison. The BIS series are revised histories.

## Files to obtain outside Git

The [ignore rules](../../.gitignore) exclude CSV, Parquet, workbooks, logs, ingested data and **all of `reports/forecasting/`**, including JSON manifests. Historical handoffs link to local outputs. Their presence on one machine gives no access in a clone. Keep provider files, predictions and numeric references out of Git. No shared location or redistribution approval is established here. Request access from the owner under provider and course terms. Stop at a hash mismatch and obtain the pinned version.

- **Alexandre** supplies the October 8, 2026 [BIS observations](prompt2/core/bis_snapshot.json) as `$archive/observations.parquet`. The README checks the hash after copying. No other BIS file is required to run the retained studies.
- **Alexandre** supplies the read-only cache as `$archive/neural_project_2026-12-01/`. Copy `manifest.json`, `prepared.json`, `{inputs,fx_masked,predictions,primary_predictions}.parquet`, `{scored_support,coverage,summary}.csv` and all six complete `h{1,3,12}_credit{0,1}/` directories including checkpoints and parameters. The [hash inventory](prompt2/core/verified_hashes.json) lists individual payloads and the checkout files used to verify them. The archived manifest digest begins `9bba4d755373`. The README compares the entire audited inventory and checks the Prompt 2 headline digest, so no separate ignored reference CSV is needed.
- **Nicolas** can supply the exact [December 8 EPU and GPR workbooks](prompt2/nicolas/inputs-external.json) if the official downloads below change. Both series run through November 2026. October workbooks remain unidentified.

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

## Compare a fresh core refit

Use the shell from README step 4. Confirm the output directory was absent **before** running and the runner printed six `CALIBRATED`, six `COMPLETE`, no `REUSE`, then `SUMMARY`. Existing checkpoints can resume silently. A new summary alone cannot prove new fits.

```sh
audit=$(mktemp -d)
echo "$audit"
python docs/final_submission/prompt2/core/rescore.py "$PWD" "$refit" "$audit"
echo "04286c94c116f2d86ab51d82f1da6720b020dadf1faf81590f8011e5f255e6f5  $audit/headline_six_cases.csv" | shasum -a 256 -c -
```

This checks the refit's own summary and the historical table digest. For the row-level comparison, point `archive` at the approved cache parent from step 2. Keep it outside the refit checkout.

```sh
cache="$archive/neural_project_2026-12-01"
python docs/final_submission/compare_refit.py "$cache" "$refit" "$audit"
```

Expect 768,672 unique matching keys and exact actuals. The [comparison](compare_refit.py) checks the archived and audited hashes, reports maximum forecast drift, saves all 48 changes to `$audit/refit_deltas.csv` and tests an absolute tolerance of 1e−10 percentage points and six strict wins. Record any difference even if the rankings agree. The [core runbook](../reports/neural_project_reproduction.md) covers optional analyses and historical report rendering.

## Fed and politics

Start a separate clean checkout with the verified BIS observations staged as in README step 2. Use Python 3.14.3. The [version list](prompt2/nicolas/package-versions.txt) constrains the packages used here. The Prompt 2 shell script records an old local workspace.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
lane=docs/final_submission/prompt2/nicolas
python -m pip install -c "$lane/package-versions.txt" numpy pandas scipy scikit-learn pyarrow openpyxl xlrd pytest
python -m pip check
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_us_politics.py
```

Expect 17 passed. If permitted, download from the authors in this empty checkout or stage the pinned files at the same two paths. Skip the downloads if files are already staged.

```sh
mkdir -p data/raw/epu data/raw/gpr
curl -fL -o data/raw/epu/US_Policy_Uncertainty_Data.xlsx https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx
curl -fL -o data/raw/gpr/data_gpr_export.xls https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls
```

Run the following only with the pinned inputs. Stop on any failed check. Output goes outside the tracked Prompt 2 lane.

```sh
echo '62797c0d11bbf77e3ccdeba225d694c5fcf31af7ea9c2caab46d6ca946f7c3aa  data/raw/epu/US_Policy_Uncertainty_Data.xlsx' | shasum -a 256 -c -
echo '78b4329f756fc51aed4f06371e78212aa27e05b5ed2ed4751d1a80eed1bf9c7d  data/raw/gpr/data_gpr_export.xls' | shasum -a 256 -c -
python "$lane/convert_downloaded_indices.py"
python scripts/build_us_political_features.py
shasum -a 256 -c "$lane/feature-sha256.txt"
fed=$(mktemp -d)
echo "$fed"
python "$lane/sample_coverage.py" "$fed"
python scripts/run_us_politics.py fed_confirmation interactions_timing --workers 6 --output-dir "$fed"
checks="$PWD/docs/final_submission/fed-results.sha256"
(cd "$fed" && shasum -a 256 -c "$checks")
```

Expect four feature and six result hash matches on the tested setup. The [configuration](../../config/us_politics.json) uses annual pooled Ridge refits and 100 placebo draws for confirmation. Report the change in pooled three-month R² versus zero, in percentage points relative to `A_existing`. The early check (Jan 2004–Dec 2009) excludes credit and uses 24 validation months. The development period (Jan 2010–May 2026) includes credit and uses 36. The later result informed model design.

The [plain stance protocol](../us_politics/fed_stance_confirmation_protocol.md) failed its early check. The [interaction rule](../us_politics/interactions_timing_protocol.md) requires a positive early sign and a positive, Holm-significant later gain. It passes on December inputs. The early gain alone is inconclusive. Use the [corrected BRL treatment](../us_politics/README.md) and leave the order of interaction design versus inspection of early plain-stance results open. Stance uses BIS, but the Holm family includes the two external indices. The frozen screen (F3) is design history only.

## Clustering and depth

With the README core environment, pinned BIS and a new output directory, check Nicole's fixed lists against the [clustering settings](../../config/clustering_handoff.json) and [notebook](../../notebooks/3mo_fx_results.ipynb).

```sh
out=$(mktemp -d)
lane=docs/final_submission/prompt2/nicole
python "$lane/check_cluster_provenance.py" > "$out/cluster-provenance.json"
cmp "$lane/cluster-provenance.json" "$out/cluster-provenance.json"
```

Expect silent equality. The Jan 2011–Dec 2019 cluster fit overlaps the Jan 2018–Dec 2019 first test window. Keep this retrospective analysis exploratory. Cell 47 averages currency-level medians of rolling-window R² on clipped, scaled targets. Exclude N1 until Nicole provides the [keyed forecast export and input provenance](prompt2/nicole/lane.md), including window IDs, scales and historical provider responses.

Depth (D1) remains a qualitative historical follow-up. The [frozen config](../../config/deep_neural.json) and [procedure](../reports/deep_neural_reproduction.md) are tracked. The matching original core manifest and the entire `reports/forecasting/deep_neural_2026-12-01/` bundle are local. A new core manifest changes the depth fingerprint. Omit depth counts and rankings unless Alexandre preserves both original bundles with authorized access and verifies the six-case depth workflow. The evaluation period had already informed development.
