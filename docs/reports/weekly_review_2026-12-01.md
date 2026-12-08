# Weekly content review and presentation notes

1 December 2026. Scope: the completed 30 November feature/policy, clustering and forecast-diagnostic runs, the 1 December core neural experiment, and the existing data/handoff material they depend on. Earlier policy collection and the synchronized loader are reviewed as foundations, not presented as new work this week.

The presentation conclusion is **no broad forecasting advantage established on the tested historical samples**. This is a useful negative result with a reproducible comparison. It is not a claim that all forecasting models fail, that policy is irrelevant, or that joint-currency neural forecasting has been tested.

## Numerical and provenance review

The [reconciliation script](../../scripts/review_weekly_results.py) verified 60 top-level outputs across four experiment manifests, seven neural analysis outputs, 42 case outputs, and 47 input/implementation source records. It recomputed all 48 full-panel model/horizon/credit summary cells from currency-level scores, checking RMSE ratios, out-of-sample R-squared, currency wins and sample counts. All agree with the saved results. No models were refitted and no new test-suite pass is claimed.

The existing focused suites recorded 22, 38, 46 and 51 passing checks for the respective workstreams. They overlap and should not be added into a count of unique tests. Their scope is recorded in their original validation reports.

| Experiment | Forecast design | Metric and comparator | Defensible conclusion |
| --- | --- | --- | --- |
| Policy/interaction screen | Three-month targets; chronological fit/tuning blocks; 4,172 matched targets from 2017 | Mean of absolute currency RMSEs; compare additions with the same procedure without them | Selected policy fields and the two stress interactions do not lower aggregate RMSE. This is a limited coverage/specification result. |
| Clustering screen | Same three-month observations; nine-month primary correlations and dated selected inputs | Mean currency RMSE; shared-selection grouped Ridge vs pooled Ridge and historical mean | Grouped RMSE is 4.737 vs 4.765 pooled, but 4.707 for the mean. Grouping is not a confirmed improvement over the strongest simple reference. |
| Longer-window diagnostics | 18-month correlation sensitivity, then dated reselection and mean blending | Same screen metric and scoring rows | Small RMSE advantages coexist with worse MAE and only 9–12 currency wins. Omitting Argentina's score reverses every 18-month candidate's advantage. |
| Core neural experiment | Monthly expanding fits from January 2010; horizons 1/3/12; credit on/off | Mean of each currency's model/random-walk RMSE ratio | Random walk ranks first in all six full-panel comparisons. No neural average ratio is below one in any of 54 architecture/horizon/credit/group cells. |

**Do not combine the absolute RMSEs from the first three rows with the relative RMSE percentages from the last row into a model ranking.** Dates, refitting, inputs and metrics differ. Historical mean winning the screen and random walk winning the core experiment are compatible findings.

## Exact interpretation of the core results

The lowest-error neural design displayed for each historical case is a summary, not an architecture selected prospectively for deployment. With credit, the one-month embedding and three-/twelve-month shared networks have:

| Horizon / displayed model | Extra error vs random walk | Mean currency out-of-sample R-squared | Currencies beating random walk |
| --- | ---: | ---: | ---: |
| 1 month, embedding | +1.772% | -3.626% | 4/39 |
| 3 months, shared | +2.439% | -5.035% | 5/39 |
| 12 months, shared | +3.604% | -7.897% | 9/39 |

These R-squared values are computed separately by currency and then averaged. They are not obtained by squaring the headline average RMSE ratio. Ordinary regression R-squared uses a different reference.

The original project brief explicitly requires forecasts with and without dollar credit. The intended signal is global dollar financing conditions, and the comparison asks whether it adds predictive information beyond the other inputs. The main objective remains beating no change. Credit is an input ablation, not an estimate of the causal effect of lending. Each credit version is fitted and calibrated separately. At twelve months, shared extra error falls from 7.2% to 3.6%, but its paired interval crosses zero. Individual extra error falls from 13.5% to 10.3%; embedding rises from 5.9% to 16.1%. None beats random walk on the primary score. Directional accuracy of 60.9% for twelve-month elastic net coexists with 1.8% extra error; getting the sign right does not settle magnitude accuracy or trading profitability.

The shared three-month network improves only ARS, BRL, PHP, RSD and TRY. Its favorable pooled score (-0.7%) becomes unfavorable (+1.7%) when Argentina's score is omitted. This recalculates a score without changing any fits or the primary roster.

## Scope correction: what clustering has and has not answered

The grouping screen fits scalar Ridge forecasts separately by currency group. The current shared and embedding networks pool **weights across currency rows**, using each row's local and common predictors. They do not consume the synchronized full vector of other currencies' histories and do not produce a joint multi-currency output.

The existing [handoff notebook](../../notebooks/05_r2kmeans_methodology_audit.ipynb) supports a different question: synchronized inputs and masked multi-currency targets, with an all-currency versus grouped neural comparison. That comparison remains unrun. Neither the scalar Ridge result nor this compact neural experiment rejects that design. Cluster coherence, silhouette and ARI also do not directly measure forecasting value.

The noise checks are component checks: routing is rebuilt while selected lists stay fixed, and two separate selector refits retain 8/10 features while other pieces stay fixed. The 4.734–4.744 RMSE range does not establish complete joint-pipeline robustness or a unique economic explanation.

## Professor's remarks: honest completion status

- **Completed in the diagnostic work:** trailing nine-month correlations, alternative windows, cutoff-specific groups/thresholds, isolated policy additions, routing noise, a limited feature-selection noise check, and comparison of shared vs group-specific selection.
- **Existing foundation reused:** 42 selected public policy statements across 16 currencies, 14 in the forecasting roster. Historical IRR descriptions remain separate from predictive inputs. Dates are conservative public/effective assertions; the ledger is incomplete.
- **Still open:** comprehensive FX intervention coverage, independent-versus-Fed policy moves, IMF/debt events, US political/Fed-pressure features, real-time vintages, and numerical harmonization of the teammate's 35 predictor recipes with the exported dataset. Missing records are not evidence of no policy.
- **Literature:** the three client references frame the design and limitations. The policy/stress screen is an adaptation, not a numerical replication of the smart-carry paper. No carry-return comparison is available.

## Suggested five-minute delivery

1. **Opening / page 1:** “We completed the matched model comparison and tested whether the apparent gains survive stronger benchmarks and currency-level checks. The main outcome is negative but clear: no broad advantage is established.”
2. **Methods / page 2:** “The core run uses existing histories, dated lags and matured training outcomes. Tuning ends before 2010. The separate feature screen uses different blocks, so we keep its conclusions separate. Some requested exogenous coverage is still missing.”
3. **Networks / page 3:** “Sharing model weights generally beats fitting separate compact networks, but every network remains above random-walk error on average. This applies to both economy groups and these particular training settings.”
4. **Credit / page 4:** “Credit is model-dependent. It improves two twelve-month procedures and worsens the embedding model. Improvement relative to a weaker model is not the same as beating the benchmark.”
5. **Clustering / page 5:** “The longer-window screen's apparent win is concentrated. It raises MAE, wins in a minority of currencies, and reverses when Argentina's score is omitted. The joint-currency neural question remains open.”
6. **Close / page 6:** “Keep the negative core result. If joint forecasting is the intended role of clustering, define exactly that comparison next, with training-only budget checks and a fixed evaluation plan. Complete public-information timing before adding more policy features.”
7. **Reference / page 7:** Use only for questions about credit inputs, network architecture or the relationship between error ratios and out-of-sample R-squared.

## Wording to keep precise

| Avoid | Use |
| --- | --- |
| “Neural networks cannot forecast FX.” | “These compact networks do not lower average normalized error on this sample.” |
| “Clustering does not work.” | “The scalar grouping screen has not established an advantage over the historical mean; joint-currency neural forecasting remains open.” |
| “The 18-month window wins.” | “It has a small exploratory RMSE advantage, with worse MAE and concentrated gains.” |
| “The policy features are irrelevant.” | “These selected policy fields did not improve this matched screen; coverage and specification remain limited.” |
| “Our results are leakage-free.” | “Training chronology and preprocessing were checked; revised histories and retrospective sample masks limit real-time validity.” |
| “Significant credit improvement.” | “A paired conditional interval is below zero for one fitted procedure; it is not causal or post-selection inference.” |

Sources: [core review](neural_project_review_2026-12-01.md), [clustering review](clustering_iteration_review_2026-11-30.md), [diagnostic review](forecast_diagnostics_review_2026-11-30.md), [policy/interaction result](literature_check_2026-11-30.md), [feature inventory audit](../data/feature_iteration_audit_2026-11-30.md), [policy coverage](../data/currency_policy_audit.md), [literature bridge](../data/client_literature_bridge.md), [machine-readable reconciliation](assets/weekly_review_2026-12-01.json).
