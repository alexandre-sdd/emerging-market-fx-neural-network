# Prompt 4 verification and follow-up

December 14, 2026 · Alexandre, core owner · [Reproduction and exhibit map](REPRODUCTION.md)

## What Prompt 4 established

The checkout started on `codex/prompt4-submission-guide` at `b9f74ac`, two documentation commits above `8803850`. At inspection the only working-tree change was the untracked Prompt 3 handoff. Prompt 4 left it untouched. Prompt 4B subsequently tracked the historical handoff and marked local-only artifact paths. The [exhibit map](REPRODUCTION.md) is self-contained for teammates without that file.

- `988661c` shortened the root README, preserved the older workflows with adjusted links in [PROJECT_REFERENCE.md](../PROJECT_REFERENCE.md) and added REPRODUCTION.md. `b9f74ac` appended the bounded verification note. Neither changed code, dependencies, configurations or evidence files.
- The original clone was at `988661c`. Its note records a fresh Python 3.15.2 install from local wheels, pip check and four smoke passes. The pytest cache lists the four test IDs. The clone contained the pinned BIS file and five prepared outputs. The separate audit's verified hashes matched Prompt 2, as did the six-case CSV bytes. There was no standalone Prompt 4 test transcript in Git.
- **Prompt 4 stopped after preparation and rescoring.** Its clone had no fitted case directories, combined forecasts or run manifest. The comparison script in temporary storage was not evidence of execution. The original note left all six fits for release and recorded no training failure. Its comparison printed deltas but only enforced winner agreement for scores.

## Follow-up checks on the local submission branch

Fresh local clones used macOS 26.6.2 arm64. The study source, scripts, configs, notebook and scorer match `27149c1`. The README and new comparison helper were tested at `cd299be`. The separate refit, ingestion and Fed clones started at `b9f74ac`. No run used the original working tree for outputs.

| Check | What actually ran | Result |
| --- | --- | --- |
| Setup and smoke | [README](../../README.md) step 1 in a clean clone with no inputs, bundles or reference CSVs. Python 3.15.2 virtual environment, local wheels. | pip check passed, freeze matched all 16 pins, 4 tests passed. A separate PyPI download with cache disabled obtained all 16 wheels for this platform. The 15 non-pip wheels matched the local versions byte for byte. |
| BIS rebuild | [Raw alternative](REPRODUCTION.md#raw-bis-alternative) on the five local October CSVs after hash checks. | Existing Anaconda Python 3.13.5 produced the exact observations and series hashes. Python 3.15.2 with the core pins produced different bytes. All 170,722 observations matched exactly after aligning microsecond and nanosecond date dtypes. Use the hash-matching copy. |
| Cache | README steps 2–3 with those regenerated observations and a separate copy of the December 1 bundle. | All audited hashes matched. 768,672 model/seed rows, 361,728 primary rows. All 48 ratios matched exactly. The headline matched both the reference digest and the local Prompt 2 CSV byte for byte. |
| Fresh fit | [README step 4](../../README.md#4-full-refit-in-a-separate-checkout) with only the pinned observations, then the [refit comparison](REPRODUCTION.md#compare-a-fresh-core-refit). | [Runner excerpt and hashes](refit-check.txt). Empty output path, six calibrations and six completions, no reuse. 252.02 s for the runner. The separate rescore took 5.04 s. All 1,168 dated fits passed maturity checks. Calibration selections matched the cache. |
| Fresh versus archived | Compare unique origin, currency, horizon, credit, model and seed keys, actuals, predictions and all scores. | Exact keys and actuals. Maximum absolute prediction change 5.07416 × 10⁻¹² log percentage points. Prediction files and the broad summary differ in bytes. The six-case table is byte-identical, all 48 score deltas are zero and no change led every case. Passing the archive as the refit was rejected in a negative check. |
| Nicolas | [Fed procedure](REPRODUCTION.md#fed-and-politics), new Python 3.14.3 environment, 17 tests passed. Both public files retrieved Dec 14 matched the Dec 8 raw and converted hashes. Full confirmation and interaction command took 219.52 s. | Four feature hashes matched. All [six exhibit files](fed-results.sha256) matched the Prompt 2 files byte for byte, as did the placebo and coefficient CSVs. Plain stance failed early. The corrected early interaction gain was weak. Only the later gain was Holm-significant. No October-vintage claim. |
| Nicole | [Membership check](REPRODUCTION.md#clustering-and-depth) in the clean core clone. | Exact JSON match for all 39 assignments. The historical one-thread log reached the last cell, but the keyed export and input vintages remain unavailable. No new notebook fit or headline claim. |
| Depth | Read-only local check against the December 1 depth manifest, SHA-256 `52341fe0a90e6570e6ab6fc7a2d61bd787008e8673504efcb334284d3c92a005`. | Source and upstream hashes, top-level outputs and six case manifests with their listed payloads matched. No fresh depth fit or regenerated summary. Keep the history qualitative while the exact pair of bundles is local only. |

The original scorer emits a pandas deprecation warning for CSV float precision. No research logic was changed. The wider core check passed 51 tests including the four smoke tests. To repeat it in the core environment run

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_core_backtest.py tests/test_compact_networks.py \
  tests/test_core_benchmarks.py tests/test_core_inference.py \
  tests/test_neural_analysis.py tests/test_neural_panel.py tests/test_neural_dataset.py
```

## Prompt 5 decision

Draft the report and approximately 15-minute walkthrough with C1, N2 and the separate December F1/F2 results. Use the data-free smoke test for the live setup demonstration. Keep the clustering score, depth rankings, frozen-screen numbers and cross-study comparisons out. No legacy experiments were moved.

**Before freezing the handoff**, Alexandre needs to establish an approved route for the exact BIS snapshot or raw exports and the archived core bundle. A teammate should use that route from an independent checkout, install from the pinned lists, repeat the README through the refit comparison, and verify N2 and the Fed checksums. If the public workbooks change, Nicolas needs to provide the matching December files through an authorized route. This pass tested one Mac and did not establish redistribution permission.

## Prompt 4B · submission packaging

December 14, 2026. The [archive guide](../history/README.md) distinguishes historical work from the [current entry points](../../README.md). Original study scripts, package modules, tests, configs, notebooks and dated report sources are unchanged from `9743179`. The historical Prompt 3 register now travels with the repository. Private course email links and links to ignored artifacts are identified as local references.

Clean local clones on macOS arm64 used Python 3.15.2 for the core and 3.14.3 for Fed and research checks. Both submission environments matched their pinned lists including pip. Inputs came from a separate local directory containing the October BIS file, the 57 December cache files in the hash inventory and the two workbooks matching the December 8 hashes. No provider files went into Git or the source package.

- **Core and Fed runs at `40befb3`.** The README refit command took 342.56 seconds including the audit. Six cases completed without reuse. All 768,672 keys and actuals agreed, with a maximum absolute prediction difference of 5.07416 × 10⁻¹² and zero change across 48 headline scores. The new run manifest SHA-256 was `b0b51bb0af1fd6bfb1bc62c16867cff1ad2a15cf1d1e83b5c94819558f59b5eb`. The Fed command took 232.74 seconds. All four feature hashes and six result hashes matched and 17 tests passed.
- **Packaging at `faf8162`.** The launchers used for the studies, their dependencies and the research code were unchanged. A fresh clone passed the smoke, archive check, cache rescore, membership check and 56 focused tests including the five handoff safeguards. The rescore took 33.14 seconds. The extracted 98-file ZIP passed all 73 included tests without Git metadata. Preparation, rescoring and cluster reconstruction succeeded. Reusing the prepared directory for a fresh fit and overwriting an existing rescore were both rejected. The refit, clone and ZIP headline CSVs matched the same reference digest.
- **Research regression at `faf8162`.** A fresh editable development installation passed 230 tests with one optional DTW skip. With the optional clustering dependencies including tslearn 0.10.0, all 231 passed. The optional HDF5 warning does not affect these runs.

To repeat the complete research test suite in a separate Python 3.14 environment with Node available, run

```sh
python -m pip install -e '.[dev,clustering]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -q
```

An independent teammate still needs to test the authorized input handoff on another machine. The source ZIP includes the exploratory notebook with its saved display. Its presence does not establish a forecast-level reproduction.
