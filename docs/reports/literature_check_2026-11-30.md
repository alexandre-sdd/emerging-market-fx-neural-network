# Policy and interaction checks: tonight's result

30 November 2026 | Three-month FX forecasts | 39 currencies

**Result:** neither the dated-policy additions nor the two country-by-stress interactions improved aggregate forecast error in this screen. The simple currency training-mean forecast still leads. This is a completed diagnostic result, not a claim of new forecasting skill.

## Repository update

Fetched all remote branches and tags. Local main and the active work branch were fast-forwarded to **1fc382b**, bringing in the updated 34-cell feature-selection notebook. All 45 pre-existing modified/untracked files were verified unchanged immediately after the pull. No remote push was performed.

## What we tested

Two questions were fixed in the specification before this run: (1) whether the 20 optional dated-policy fields help alone or with the three correlations, and (2) whether policy-rate/inflation differentials help more when interacted with a common FX-stress measure. Stress is also included alone as a control. Ridge and elastic-net penalties are tuned using the preceding block only.

Every model scores the same **4,172 currency-month targets**, in three chronological periods: 2017-19, 2020-22 and 2023-August 2026, with only realized targets. The original Ridge forecasts reproduce to **1e-10**. This reuses the local BIS snapshot through August 2026; it is not a new real-time data release or an unseen holdout.

## Complete result table

Lower RMSE is better. The beat-no-change count is calculated separately for each currency over all scored periods. Direction scores exclude zero actual/predicted changes; their denominators are exported. No change has no directional signal.

| Model | Mean currency RMSE | Currencies beating no change | Direction correct |
| --- | ---: | ---: | ---: |
| Original 10, Ridge | 4.815 | 4/39 | 53.6% |
| + correlations | 4.773 | 6/39 | 53.7% |
| + dated policy fields | 4.822 | 5/39 | 54.1% |
| + correlations + dated policy fields | 4.778 | 6/39 | 53.9% |
| + stress main effect | 4.797 | 6/39 | 54.1% |
| + stress and two interactions | 4.799 | 6/39 | 54.1% |
| Elastic net: stress main effect | 4.816 | 8/39 | 54.4% |
| Elastic net: stress and two interactions | 4.830 | 6/39 | 54.3% |
| No change | 4.784 | 0/39 | Not defined |
| Currency training mean | 4.707 | 12/39 | 52.1% |

## What each addition changed

Positive differences mean **higher error**. Intervals are conditional on the fitted/tuned models and use 500 synchronized six-month block draws; they do not adjust for trying several model variants.

| Addition | Compared with | RMSE change | Conditional 95% interval |
| --- | --- | ---: | ---: |
| Dated policy fields | Original 10 | +0.0066 | [-0.0037, +0.0129] |
| Dated policy fields | Original 10 + correlations | +0.0056 | [-0.0020, +0.0107] |
| Two interactions, Ridge | Same Ridge with stress main effect | +0.0023 | [-0.0067, +0.0134] |
| Two interactions, elastic net | Same elastic net with stress main effect | +0.0142 | [+0.0029, +0.0232] |

Policy fields reduce RMSE in only **1/3 periods** against the original model and **1/3** when correlations are already present. The two interactions improve only **1/3** Ridge periods and **0/3** elastic-net periods. These results support keeping the simpler controls while investigating coverage and specification.

## Connection to the client's literature

- **Filippou et al. (2021):** motivates testing country fundamentals interacted with global conditions and using shrinkage. This run tests that idea on available variables; it does not reproduce the paper's data or result. [Pinned working paper](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf).
- **Cheung et al. (2019):** motivates reporting errors by currency and direction as well as aggregate RMSE. The directions and magnitudes can tell different stories. [Author copy](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf).
- **Clark and West (2007):** motivates attention to nested-model forecast comparisons. Formal p-values require an appropriate estimation/inference design; none are attached automatically to this tuned penalized panel. [Author copy](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf).

## Limits and the next focused step

The stress proxy is a cross-currency median absolute monthly FX change, not daily global volatility or its AR innovation. The model uses three-month targets and the existing mixed currency sample rather than reproducing the paper's one-month developed-currency design, zero-intercept restriction, ERIC tuning or monthly recursive refits. An unsuccessful proxy experiment does not contradict the original paper.

The announcement ledger remains incomplete and the existing peg exclusions remain in place. No new holdout was created. Policy rates are explanatory proxies, not investable funding rates; these forecasts do not establish smart-carry returns.

**Next focused step:** agree on a more faithful paper-aligned specification and missing inputs, then predefine the horizon, sample, shrinkage/intercept rules and benchmark before running further alternatives. Preserve the isolated policy comparison as the baseline for any expanded ledger.

## Reproduction and checks

Run .venv/bin/python scripts/run_literature_quick_win.py, then .venv/bin/python scripts/build_literature_readout.py. The frozen configuration, full fold scores, per-currency skill, directional counts, tuning grid, fitted coefficients, coverage and hashes are saved with the results.

The local environment had offloaded SciPy files and a stalled system-font scan. This run used SHA-verified, exact-version package wheels in /private/tmp/fx-runtime-20261130, plus a temporary cache containing four bundled fonts. The original virtual environment was left unchanged. On this machine, the temporary bootstrap can run the script with: .venv/bin/python -S /private/tmp/fx-runtime-20261130/run.py scripts/run_literature_quick_win.py. A fresh/hydrated environment can use the standard command.

**Verification:** 22 relevant tests passed, covering the new interactions, fitted-model timing, missing values and existing correlation/RFE logic. Broader suite collection was interrupted by offloaded runtime/font files; no new full-suite pass is claimed. Experiment checks independently verify identical scored targets and exact baseline reproduction.

[Client literature bridge](../data/client_literature_bridge.md) | [Frozen specification](../../config/literature_quick_win.json) | [Full fold scores](../../reports/forecasting/literature_screen_2026-11-30/fold_summary.csv) | [Result manifest](../../reports/forecasting/literature_screen_2026-11-30/manifest.json)
