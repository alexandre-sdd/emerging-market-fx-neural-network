# Submission evidence and input inventory

The source revision used by the core, clustering and Fed checks was `27149c1`. The runners, model code and study configurations are unchanged in the submission-guide branch. C1 is the report anchor. F1 uses the December inputs. F2 and F3 are policy-study exhibits within the scope below. D1 is conditional on keeping the depth subsection. N2 documents the notebook's chronology and N1 stays exploratory pending forecast-level evidence.

## Claim-to-command map

Commands run from the applicable checkout root. The [root guide](../../README.md) sets up the core environment and separates cache verification from the full refit.

| Claim | Generating command | Exact inputs | Evidence and clone availability |
| --- | --- | --- | --- |
| **C1 · No change led all six core cases** | `python scripts/run_neural_project.py` fits all six cases in an empty output path. `python scripts/run_neural_project.py --prepare` followed by `prompt2/core/rescore.py` with the saved bundle rebuilds the headline without fitting. | October 8 BIS observations, [core configuration](../../config/neural_project.json), and [research sample](../../config/research_sample.json). The cache check also requires the December 1 core bundle. | [Core run record](prompt2/core/lane.md) and [hash audit](prompt2/core/verified_hashes.json) are tracked. The reference `prompt2/core/headline_six_cases.csv`, `case_support.csv`, and all numerical outputs in `reports/forecasting/neural_project_2026-12-01/` are ignored. |
| **F1 · Plain Fed stance improved the development Ridge and failed the early check** | Build political features, then `python scripts/run_us_politics.py fed_confirmation interactions_timing --workers 6 --output-dir docs/final_submission/prompt2/nicolas/full` in a fresh checkout. | Same BIS snapshot, [Fed configuration](../../config/us_politics.json), and the December workbook inputs below. The plain Fed specification uses BIS predictors, while the stock runner also builds the uncertainty block. | [Owner run record](prompt2/nicolas/lane.md) and [early verdict](prompt2/nicolas/full/fed_confirmation/verdict.json) are tracked. `full/fed_confirmation/summary.csv`, `full/interactions_timing/timing.csv`, and other numerical CSVs in the Fed lane are ignored. |
| **F2 · Interactions met the study's rule on December inputs** | Same command as F1. | The interaction estimates use BIS and the versioned country groups. The Holm family also uses the uncertainty block, so the dated EPU/GPR bytes matter. | [Interaction protocol](../us_politics/interactions_timing_protocol.md) is tracked. `prompt2/nicolas/full/interactions_timing/interactions.csv` is ignored. The interaction design's timing relative to inspection of the early plain-Fed result is still open. |
| **F3 · Frozen-screen results motivated annual refits, if shown** | `python scripts/run_us_politics.py --quick --workers 3 --output-dir docs/final_submission/prompt2/nicolas/quick` | Same December inputs and Fed configuration. The deterministic screen scores reproduced with the smoke settings. | `prompt2/nicolas/quick/frozen_screen/summary.csv` is ignored. [Run commands](prompt2/nicolas/run_commands.sh) are tracked and record the original local layout. |
| **D1 · Depth helped the individual models on the historical sample, if retained** | `python scripts/run_deep_neural.py --calibrate-all`, then `--case H:C` for all six core cases, then `--summarize`. | [Frozen depth configuration](../../config/deep_neural.json), the same BIS file, and the matching prepared core bundle and saved reference predictions. | [Depth runbook](../reports/deep_neural_reproduction.md) is tracked. The `reports/forecasting/deep_neural_2026-12-01/` manifest, predictions, case artifacts and `summary.csv` are ignored. Refit all six depth cases if retaining the quantitative 6-of-6 and 0-of-18 claims. |
| **N2 · The early rolling evaluation uses retrospective memberships** | `PYTHONPATH=src python docs/final_submission/prompt2/nicole/check_cluster_provenance.py` | October BIS observations, [research sample](../../config/research_sample.json), [clustering configuration](../../config/clustering_handoff.json) and the [committed notebook](../../notebooks/3mo_fx_results.ipynb). | [Matching 39 assignments and fit dates](prompt2/nicole/cluster-provenance.json) are tracked. The BIS observations are ignored. |
| **N1 · The committed display gives +0.022, exploratory only** | `python docs/final_submission/prompt2/nicole/notebook_handoff.py rebuild-saved "$PWD" "$out"` rebuilds the display from printed medians. A full notebook run with the documented one-thread settings and `--export` is the forecast-level path. | The saved cell output is tracked. Rerunning needs the same BIS files and historical Yahoo Finance, FRED, World Bank and GPR responses. Exact historical responses and the saved forecast export are unavailable. | [Notebook](../../notebooks/3mo_fx_results.ipynb), [lane notes](prompt2/nicole/lane.md) and [export helper](prompt2/nicole/notebook_handoff.py) are tracked. `saved-headline-display-check.csv`, the one-thread execution log and all fresh forecast exports are absent from a clean clone. |

## Files to obtain outside Git

Ask the designated owner for access to the exact files via a course-approved private location, subject to the source terms. As of this handoff a shared delivery location and permission to redistribute the provider files have yet to be confirmed. The repository has the checksums and source identifiers. Current provider downloads may contain revisions.

| Owner | File and placement | Identity and availability |
| --- | --- | --- |
| Alexandre | Place `observations.parquet` at `data/ingested/observations.parquet` in each core, depth or Fed checkout. Keep the matching `series.parquet` and `manifest.json` alongside it when staging the canonical BIS snapshot for the notebook. | Archived October 8, 2026. Core observations SHA-256 is `91b8d8bb6f246ace06ad1504aa975dfa11ea3faab3a58ee237b1fd452be2f45e`. [BIS dates and raw/output hashes](prompt2/core/bis_snapshot.json). All of `data/ingested/` and the raw BIS exports are ignored. |
| Alexandre | Keep a read-only copy of the complete December 1 core bundle, originally at `reports/forecasting/neural_project_2026-12-01/`, **outside the checkout that will write outputs**. Preserve all six case directories plus the top-level manifest, prepared marker, combined and primary predictions, inputs, masked FX, support, summary and coverage. | [Bundle and per-case hashes](prompt2/core/verified_hashes.json). Bundle manifest SHA-256 is `9bba4d7553735aae9fb31ae17f5c68109dafd22573ecfbd59ec71e37f469a4cb`. The entire bundle is ignored. |
| Alexandre | Obtain the independently saved `docs/final_submission/prompt2/core/headline_six_cases.csv` from the Prompt 2 handoff. It can stay alongside the archived bundle as long as its path is passed to the comparison. | SHA-256 is `04286c94c116f2d86ab51d82f1da6720b020dadf1faf81590f8011e5f255e6f5`. This CSV is ignored. The [tracked core run record](prompt2/core/lane.md#six-case-headline) displays the rounded headline. |
| Alexandre | If keeping D1, obtain `reports/forecasting/deep_neural_2026-12-01/` and its matching core bundle through the same private route. The depth runner reads core artifacts at the path in `config/deep_neural.json`. For a fresh depth refit use an empty depth output path in an isolated checkout. | The depth bundle is ignored. Its `manifest.json` binds the prepared core snapshot, source and case payloads. |
| Nicolas | For the December Fed workflow, stage `data/raw/epu/US_Policy_Uncertainty_Data.xlsx` and `data/raw/gpr/data_gpr_export.xls` as downloaded on December 8, 2026. Obtain the ignored reference CSVs from the Fed lane for verification. | [Official source URLs and exact raw/converted hashes](prompt2/nicolas/inputs-external.json). The original October workbook vintage is still unavailable. The generated `data/external/` CSVs are also ignored. |
| Nicole | Request the historical external responses, exact BIS identification, the completed notebook and the keyed `forecasts.parquet`. | These artifacts are unavailable in the handoff. [Source, environment and notebook procedure](prompt2/nicole/lane.md). Keep the notebook exploratory until the forecast-level evidence is recovered. |

Do not add data, workbooks, caches, generated predictions or numeric reference files to the source branch. For the final submission, handle supporting data and artifacts through the authorized channel. The historical README includes download commands for earlier experiments and current-source refreshes. Use the checksums above to identify the pinned snapshots.

## Feed the Fed runner the pinned December inputs

Use a separate Python environment. The [Fed lane log](prompt2/nicolas/lane.md) records Python 3.14.3 and the [package versions](prompt2/nicolas/package-versions.txt) used there. With both pinned workbooks staged, compare their SHA-256 hashes to [the recorded hashes](prompt2/nicolas/inputs-external.json), then use the existing converter and feature builder.

```sh
export PYTHONPATH="$PWD/src"
python docs/final_submission/prompt2/nicolas/convert_downloaded_indices.py
python scripts/build_us_political_features.py
shasum -a 256 -c docs/final_submission/prompt2/nicolas/feature-sha256.txt
python scripts/run_us_politics.py fed_confirmation interactions_timing --workers 6 \
  --output-dir docs/final_submission/prompt2/nicolas/full
```

Run in a separate checkout so generated evidence stays separate from the archived reference. The stock runner writes summary tables. This workflow uses the December workbook vintage.

## Compare a fresh core refit

After the full runner finishes in the refit checkout, set `cache` and `reference` as in the root guide. Check that all six case manifests were created by this run. Rescore the fresh forecasts into a separate audit directory, then compare every forecast key, realized target and headline score against the saved evidence:

```sh
refit="$PWD/reports/forecasting/neural_project_2026-12-01"
audit=$(mktemp -d)
python docs/final_submission/prompt2/core/rescore.py "$PWD" "$refit" "$audit"
python - "$cache" "$refit" "$reference" "$audit/headline_six_cases.csv" <<'PY'
from pathlib import Path
import sys

import pandas as pd

cache, refit, reference, headline = map(Path, sys.argv[1:])
keys = ["origin", "currency", "horizon", "credit", "model", "seed"]
columns = [*keys, "actual"]
saved_rows = pd.read_parquet(cache / "predictions.parquet", columns=columns)
refit_rows = pd.read_parquet(refit / "predictions.parquet", columns=columns)
pd.testing.assert_frame_equal(
    saved_rows.sort_values(keys, ignore_index=True),
    refit_rows.sort_values(keys, ignore_index=True),
    check_exact=True,
)
saved_scores = pd.read_csv(reference, index_col=["horizon", "credit"])
refit_scores = pd.read_csv(headline, index_col=["horizon", "credit"])
pd.testing.assert_index_equal(saved_scores.index, refit_scores.index)
pd.testing.assert_index_equal(saved_scores.columns, refit_scores.columns)
print("Headline deltas (percentage points of excess RMSE)")
print((refit_scores - saved_scores).to_string())
pd.testing.assert_series_equal(saved_scores.idxmin(axis=1), refit_scores.idxmin(axis=1))
print(f"{len(refit_rows):,} forecast keys and realized targets agree. All six winners agree.")
PY
```

Keep the score deltas with the refit log and record any differences before reporting C1. The test compares the original forecasts with newly fitted forecasts only when the six fits have run from an empty output path. A cache-to-cache check establishes the scoring path.

## Bounded Prompt 4 verification

December 14, 2026. A fresh local clone at `988661c` had no staged BIS data, core or depth bundles, saved core table, or Fed timing CSV. On macOS 26.6.2 arm64, a fresh Python 3.15.2 environment installed the core pins from a local wheel cache. `pip check` passed and the data-free smoke command passed all four tests.

After staging the verified BIS observations, `scripts/run_neural_project.py --prepare` rebuilt the inputs. The existing `rescore.py` audited 768,672 cached forecast rows, including 361,728 primary rows. All 48 headline scores matched exactly. The rebuilt `headline_six_cases.csv` was byte-identical to the saved reference, with SHA-256 `04286c94c116f2d86ab51d82f1da6720b020dadf1faf81590f8011e5f255e6f5`. Pandas emitted a deprecation warning for the existing scorer's CSV float-roundtrip option. The clean six-case refit remains a separate release check for C1.

The BIS snapshot, core cache, saved table and depth bundle were available locally. An authorized distribution location for the ignored artifacts remains to be confirmed. The December Fed workbooks were absent from the local project, along with Nicole's historical external inputs and forecast export. The bounded verification covered the core smoke, preparation and cached headline.
