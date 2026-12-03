**Clustering and external features — shared to-do list**

**1 December meeting update:** clustering-heavy development is deprioritized while
the core forecasting work checks training stability. Separate per-currency and
deeper networks are already tested; smaller batches, a lower learning rate and
more seeds remain open. The Fed-feature workstream is closed as a negative result
by team decision, pending archival of its evidence. See the
[reconciled meeting update and action list](reports/meeting_followup_2026-12-01.md).
The older checklist below remains a record of the earlier work.

Updated 30 November 2026. Suggested owners need team agreement. Check a task only when its deliverable exists. [Detailed research plan](clustering_exogenous_plan.md).

**Current outcome:** a reproducible BIS-only forecast screen, a source ledger and a v2 dataset with 43 predictor types, monthly tables and neural sequences. The policy audit covers all 39 forecasting currencies plus AED, HKD and SAR in descriptive tables.

Today's work session:

1. Coding support builds and runs the correlation/policy prototype, validates it, and exports the first results.
2. Completed: six formal CNY events and DKK's EUR-band parameter announcement are documented in the ledger, alongside the MYR/CHF starter records.
3. Completed: the CHF/EUR review identifies a high-correlation floor period, the January 2015 break and high correlation without the floor. Its annotated chart separates the policy episode from rolling-window memory.
4. Review the matched forecast table and choose the next feature block from validation evidence. Keep intervention, IMF/debt collection and neural training as later checklist items unless time permits.

| Workstream | Suggested owner | Deliverable |
| --- | --- | --- |
| Data and feature implementation | Alexandre + coding support | Reusable correlation/policy features and a reproducible run |
| Historical arrangements and explanations | Alexandre; Nicolas if available | Dated announcements and annotated correlation episodes |
| Forecasting and robustness | Forecasting teammate, to agree | Matched feature comparisons and sensitivity results |
| Literature and review | Shared | Paper comparison and reviewed experiment settings |

**First: BIS-only prototype**

- [x] Inspect the saved dataset and document the existing seven local and three global predictors.
- [x] Document missing policy/CPI sources, partial country-credit coverage, and the effect of existing peg exclusions.
- [x] Save the initial experiment settings before running the new forecast screen: primary horizon 3 months, correlation window 9 months, alternatives 6/12/18, and existing 2019/2022 split cutoffs. [Settings](../config/clustering_exogenous.json).
- [x] Calculate monthly rolling pair correlations on raw and median-adjusted returns; require uninterrupted paired observations and export observation counts.
- [x] Export compact EUR, CNY and fixed-group peer-correlation features, plus training-fitted high/low flags and missingness information.
- [x] Derive domestic/US policy changes and three-month policy divergence using the existing publication lag; do not turn carried observations into policy actions.
- [x] Check future-data invariance, window resets, missing values, fixed memberships and mature training targets. 47 related tests passed with a noninteractive plotting backend.
- [x] Run a matched pooled Ridge screen: existing features; + correlation; + policy changes; + both. This is the BIS-only prototype; arrangement features enter later.
- [x] Export per-currency MAE/RMSE, equal-currency averages, zero-change and own-history controls, and a correlation timeline.

First results: the prespecified nine-month correlation features slightly improve test RMSE (4.697 → 4.668) but worsen validation RMSE (5.076 → 5.106) and trail the zero-change test forecast (4.587). There is no consistent improvement in this first screen. These are exploratory pooled-regression results, separate from joint neural forecasting.

Open [the offline findings and timeline](../reports/clustering/context/findings.html) or [written findings](../reports/clustering/context/findings.md). Share the HTML as one attachment for its embedded results and interactive charts; accompanying CSV links require sharing the report folder. Reproduce with `.venv/bin/python scripts/run_currency_context.py` from the repository root. Generated reports remain local; the script and settings reproduce them from the existing data snapshot.

**Historical evidence and source recovery**

- [x] Expand [the event ledger](clustering_event_ledger.md): six formal CNY reforms, one DKK parameter announcement, and the three existing MYR/CHF events. [Numeric research registry](../config/currency_arrangement_events.json).
- [x] For the selected verified events, record document/public/effective dates, primary evidence and dating limitations. Preserve the 2012/2014 document-date discrepancies and the delayed surviving 2015 CNY page.
- [x] Distinguish anchor/reference, band and one-sided floor. Leave the unverified announcement date for CNY's 2008 de facto stabilization unknown.
- [x] Write [three CHF/EUR observations](clustering_chf_eur_case_study.md), including a counterexample, and export the [annotated chart](../reports/clustering/context/chf_eur/case_study.html), both return views and window-exit diagnostics.
- [x] Locate the original 35-predictor study report in Downloads; verify its duplicate is identical; recover the twenty published feature descriptions and their selection counts. [Source audit](data/feature_study_source_audit.md), [inventory](../config/feature_study_inventory.json).
- [x] Fetch all origin refs and perform a fast-forward-only pull in an isolated main checkout. The inspected main snapshot was `6db7402` (28 October), with the same 25-cell `fx_cleaned.ipynb`; no RFE/RFECV source was found there. This check preceded publication of the context workflow.
- [x] Recover Nicole's generating notebook and the remaining fifteen definitions from the 17 November main commit `1fc382b`; inventory all 35 recipes. [Review and handoff](data/nicole_rfe_review_2026-11-17.md).
- [ ] Recover pinned numerical input snapshots and the 35-column matrix; the uploaded RFE cells have no saved outputs.
- [ ] Reconcile recipe units, coverage, release lags and target/scoring rules; correct the confirmed future-coverage dependency and fit preprocessing inside every internal fold.

**Next: external features**

- [x] Build [the versioned dataset](data/forecast_dataset.md) with integrated correlation/policy/NEER inputs, optional context masks, public-date announcement assertions, monthly tables and neural sequences. Reproduce with `.venv/bin/python scripts/build_forecast_dataset.py`.
- [x] Verify matching baseline/context sample eligibility, monthly/neural targets, public-date joins and source/output/archive hashes. Full suite: 128 tests passed.
- [x] Export source-level monthly data retaining observed peg intervals on the existing 39-currency roster. A full current-regime panel and the persistent-USD-peg universe extension remain separate tasks.
- [x] Extend the descriptive policy/FX panel to AED, HKD and SAR; preserve the original 39-currency forecasting roster. [Full policy audit](data/currency_policy_audit.md).
- [x] Add the available IRR histories and anchors for both pinned releases, with 2026 and unmapped cases left unknown; exclude retrospective classifications from forecasting inputs.
- [x] Build `context-v2-policies` with 42 selected public records across 16 currencies, including the Czech floor, Moroccan bands/weights, Singapore policy-band assertions and additional board/float/crawl records.
- [x] Verify v2 source/output/archive hashes, unchanged baseline inputs/targets and exclusion of retrospective IRR labels from neural inputs. Full suite: 137 tests passed.
- [ ] Complete the dated arrangement/anchor ledger across the selected currencies and convert verified entries into origin-time features.
- [ ] Audit IMF intervention data and country disclosure delays; distinguish official observations, estimates and unknown coverage.
- [ ] Add IMF approval/active-program and debt-announcement features where public dates are verified. Start with three-month recent-event flags.
- [ ] Assess White House/Congress control as an optional global block. Define a reproducible source/coding rule before adding Fed-pressure features.
- [x] Pin both IRR releases and retain source hashes, public-date provenance, coverage and missingness metadata in the versioned build.
- [ ] Recover real-time release vintages where possible; revised BIS history and assumed publication lags remain a limitation.

**Then: controlled forecasting and robustness**

- [x] Record [the next experiment specification](data/forecast_validation_plan.md): matched A–E Ridge comparisons, nested chronological folds, explicit refitting rules and a gate before neural training.
- [x] Implement and run the fold-aware Ridge/RFE runner: A–E, full v2, pooled/cluster RFE and controls; refit memberships and preprocessing at every cutoff, export 4,172 matched evaluation cells per model. [Two-page results](reports/two_page_results_2026-11-17.md). Full suite: 142 tests passed.
- [x] Isolate the 20 dated announcement fields using four matched comparisons: original inputs, + correlations, + announcements, + both. The additions do not improve aggregate error. [30 November results](reports/literature_check_2026-11-30.md).
- [x] Link the client's starting references to the design and run a two-interaction Ridge/elastic-net check with a stress main-effect control. [Literature bridge](data/client_literature_bridge.md).
- [x] Separate grouped estimation from group-specific selection using the saved pooled ten-feature lists at each fit date; export direct H/F and J/G contrasts with paired intervals. [Incremental results](reports/clustering_iteration_2026-11-30.md).
- [ ] Compare future intervention/IMF/debt additions separately; retain the isolated announcement comparison as a reference.
- [x] Compare 6/9/12/18-month correlation windows and raw versus median-adjusted returns in the pooled prototype; retain the 60-month structural reference. [Complete grid](../reports/clustering/context/forecast_summary.csv).
- [x] Test 5%/10% fixed-model numeric input sensitivity over ten seeds for baseline, full v2 and pooled RFE; synchronize shared inputs by month and preserve targets/masks/flags.
- [x] Refit memberships at four cutoffs under 5%/10% return noise over ten seeds; report ARI and changed coassignments. Retune/refit grouped Ridge and peer context in twenty noise scenarios with the saved pooled feature lists fixed.
- [x] Run two 10% pooled 43-to-10 RFE refits at the first development refit. Both retain eight clean feature types. This is a bounded selection diagnostic, separate from routing refits.
- [ ] Complete a joint clustering/selection/tuning refit stress test if required; the completed component checks do not establish full-pipeline robustness.
- [x] Report 6/12/18-month window sensitivities within the chronological folds for pooled correlations and the shared-selection grouped model; retain nine months as primary.
- [x] Diagnose the 18-month result by currency, period, relative error, loss weighting, tails, origin volatility, direction and bias. Its aggregate advantage reverses when Argentina's score is omitted; keep all 39 currencies in primary scores.
- [x] Rerun full dated pooled 43-to-10 selection with 18-month inputs and compare matched pooled/grouped Ridge. The grouped result improves only 12/39 currencies and fails the frozen progression gate.
- [x] Move to baseline-anchored shrinkage after that failure: tune mean-blend weights on preceding blocks only. RMSE 4.695 remains concentrated and MAE 3.525 trails mean 3.514. [Detailed diagnostics](reports/forecast_diagnostics_2026-11-30.md).
- [ ] Coordinate with Nicole on cluster-specific RFE and noise exports; agree on chronological splits and clustering fit dates before comparing selections. Her uploaded cluster cell currently uses fixed 10/19 lists.
- [x] Test an additional one-month disclosure delay with the effect-aware announcement builder and isolated policy comparison. It does not improve forecast error.
- [ ] Test event persistence of 1/6 months alongside the existing three-month definition if scientifically justified before the next run.
- [ ] Compare pooled and fixed-group compact joint neural models on matched origins, target cells, inputs and capacity.
- [x] Export per-currency/equal-currency errors, fixed-input-noise seed variation and synchronized six-month block intervals (500 draws). Historical evaluation remains exploratory; intervals condition on the fitted models.
- [ ] Compare anchor findings with Frankel–Wei and IRR; keep R2K as the evolving-moment method reference.

**Handoff:** share this checklist, the event ledger, the generated findings and the command needed to reproduce them. Keep historical explanations and measured forecast improvements as separate outcomes.

**Core neural project comparison - 1 December 2026**

The user explicitly requested the original neural forecasting study after the
clustering diagnostics. It is a separate primary-input comparison; the earlier
cluster-based neural escalation gate does not prevent this authorized run.

- [x] Preserve the 39-currency roster and USD-peg/period exclusions, and score 1/3/12-month targets from January 2010 on an unbalanced matched panel.
- [x] Fit random walk, direct horizon AR, Taylor-style proxy and pooled elastic net, plus a historical-mean control.
- [x] Train shared, currency-embedding and independent per-currency networks on identical core numeric inputs and masks. Keep context/RFE/retrospective classifications out.
- [x] Fix hyperparameters and epoch counts using pre-2010 data; refit monthly with mature labels and average three seeds.
- [x] Compare advanced and EMDE currencies and matched with/without-credit cases; report error ratios, direction counts, seed variation and conditional time-block intervals.
- [x] Export calendar-aware Clark-West diagnostics with nominal OLS references and explicit limits for penalized/neural models.
- [x] Produce and inspect an 18-page visual report. [Study](reports/neural_project_2026-12-01.md), [commands](reports/neural_project_reproduction.md).

The random walk wins the six full-panel primary comparisons. These compact
networks provide no broad mean-relative-RMSE gain. The report retains subgroup
exceptions and explains why pooled error and directional accuracy can differ.
