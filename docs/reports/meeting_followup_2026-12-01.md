# Meeting follow-up and revised work plan

**2 December source update:** the newly supplied `others/fx_results.pdf` already
contains deeper-network and XGBoost results. Treat the older XGBoost action below
as completed for that selected-country screen; a matched full-panel comparison
remains open. The new two-page client update and
[source review](client_update_2026-12-02_review.md) incorporate the supplied results.
The workstream's scores are now checked against the PDF, but not independently
reproduced from its generating data/code.

1 December 2026. Reconciles the supplied meeting notes with the saved core and deeper-network experiments. Results from other workstreams are recorded as team-reported findings, not independently reproduced here.

## Shareable progress update

The no-change forecast remains the strongest full-panel reference on our primary metric, the equal-currency mean RMSE ratio. In this implementation, no change and a driftless random walk are the same forecast: zero future FX change. The neural networks have not demonstrated a broad improvement over this reference or pooled elastic net.

Separate per-currency networks were already included in the original comparison. We have now also tested deeper networks, choosing between hidden widths 16 → 8 and 16 → 8 → 4 using pre-2010 validation, and retaining a one-layer 16-unit control. Deeper individual networks improve on both their original and wider counterparts in all six horizon/credit settings. However, none of the 18 deeper-network comparisons beats no change or elastic net on the full-panel primary metric. Gains are therefore relative improvements within the neural family, not an established forecasting advantage.

Training and validation behavior raises generalization concerns. Several deeper models select one epoch, and some are highly sensitive to initialization. This does not by itself distinguish overfitting, undertraining, optimizer behavior or differences between the training and validation periods. Smaller batches, a lower learning rate and more seeds are the next controlled training checks. More depth alone has not solved the problem.

Credit effects depend on the design and horizon; there is no general improvement. For example, in the original embedding model, credit raises twelve-month extra RMSE from about +5.9% to +16.1%. In the deeper embedding model it lowers twelve-month extra RMSE from +8.5% to +2.1%, still above no change. These are predictive input comparisons, not causal effects.

The clustering/RFE workstream reports promising results for selected currencies, but its scores must be reconciled to the core experiment's dates, targets, inputs and benchmark before combining conclusions. The Fed-feature workstream is closed as a negative result by team decision: reported improvements after 2010 failed the 2004–2009 check. Archive its specification and evidence rather than reopening the feature search.

## Corrections to the raw notes

| Statement in the notes | Evidence-based wording |
| --- | --- |
| No change and random walk both beat networks | There is one no-change/driftless-random-walk reference in the core implementation. Distinguish any random walk with drift explicitly if another workstream uses one. |
| Networks overfit heavily | Validation often favors early stopping, and seed sensitivity is substantial. Generalization problems are observed; their cause is not fully isolated. |
| Six features per currency | The core model has eight economic predictors without credit, plus four availability/carry flags: 12 channels. Credit adds two predictors: 14 channels. Embedding adds two learned identity values on top. |
| Around 1,000–1,200 training rows, through June 2010 | The core calibration training targets end December 2007; validation target endpoints end December 2009. Monthly expanding evaluation begins January 2010. See exact counts below. Other workstreams may use other samples. |
| Start date in the 1980s or 1993/1996 | The pinned core input table spans January 1994–August 2026. Most currencies' first eligible input month is July 2001; later starts include EUR, ARS, BAM, MYR and CNY. Raw-series coverage is not the effective estimation sample. |
| Credit helps shared and embedding a lot | Mixed and specification-dependent. Show matched credit-on/off tables instead of a blanket claim. |
| Excluding Argentina drops mean extra error from 2.4% to 1.7% | This mixes metrics. Original shared, 3m, credit-on: equal-currency extra RMSE is +2.4%; pooled extra RMSE is −0.7%. Omitting Argentina from scoring changes pooled extra RMSE to +1.7%. That is a loss of the pooled gain, not a reduction from +2.4%. No refitting was involved. |
| Try separate models and deeper networks | Already completed. Keep these as completed follow-ups; the unrun training changes are minibatches, lower learning rate and expanded seed coverage. |
| One hidden layer with eight units is too small | This was a capacity hypothesis. Wider/deeper networks were tested; added capacity is not uniformly better. |
| Positive R-squared near 3% for selected countries | Team-reported result. Verify whether R-squared is relative to the random walk or sample mean, the excluded outliers, and whether country selection used validation or test outcomes. Do not equate it to 3% lower RMSE. |

## Exact core data and split sizes

The input table contains 15,288 currency-month rows across 39 currencies before horizon-specific scoring. It is an unbalanced panel. Peg exclusions, available predictors, target maturity and the minimum 36 training observations determine usable rows. Counts below are pooled across supported currencies; they are not observations per individual network.

| Horizon | Calibration training rows | Calibration validation rows | Calibration currencies | First January 2010 fit: training rows | First forecast: currencies | Later scored rows / origins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1m | 2,772 | 851 | 37 | 3,738 | 38 | 7,715 / 199 |
| 3m | 2,698 | 777 | 37 | 3,662 | 38 | 7,633 / 197 |
| 12m | 2,331 | 432 | 36 | 3,290 | 37 | 7,260 / 188 |

At the first forecast, training observations per supported currency are min/median/max **41/102/102** at 1m, **39/100/100** at 3m and **59/91/91** at 12m. Later monthly fits expand. Credit-on/off cases use the same scored support. The full roster of 39 does not mean all currencies have enough history at every origin.

Eight economic predictors without credit: trailing 1-, 3- and 12-month FX changes; 12-month volatility; REER gap; domestic-minus-US rate and inflation differentials; broad USD index change. Four flags identify missing and carried rate/inflation values. Credit adds log USD credit stock and annual growth, lagged two quarters. Missing-value imputation, standardization and target scaling are fitted on training rows only.

## Action list in execution order

### Completed core work

- [x] Compare shared, embedding and independent per-currency networks at 1m, 3m and 12m, with/without credit.
- [x] Test deeper 16 → 8 and 16 → 8 → 4 layouts plus the one-layer 16-unit control, using a frozen pre-2010 selection rule.
- [x] Save per-seed predictions, selected epochs/layouts, matched scores, group/currency results and conditional paired intervals.
- [x] Pin down the core feature counts and split sizes above.
- [x] Produce the separate four-page deeper-network report and a cached-results notebook.

### Next: training stability, before further architectural searching

- [ ] Freeze a new experiment configuration and output bundle. Preserve the full-batch 0.01 learning-rate results as the baseline.
- [ ] Check minibatches of 32 and learning rate 0.001 on pre-2010 data first. Change batch size and learning rate in separate controls if attributing their effects. For individual networks, batches contain rows of that currency; do not equate 32 pooled rows with 32 observations for every currency.
- [ ] Record epochs **and optimizer updates**, training/validation MSE on the same unpenalized scale, batch ordering, support and elapsed time. One minibatch epoch can contain many more updates than one full-batch epoch.
- [ ] Expand to ten predefined seeds (0–9), reporting individual-seed distributions and the common ten-seed ensemble. Compare ensemble sizes consistently. Do not keep only favorable seeds.
- [ ] Choose layouts and stopping budgets from pre-2010 validation only. The individual networks currently share one budget/layout per horizon/credit setting; per-currency tuning would be a separate experiment needing a fixed rule and sufficient validation history.
- [ ] Run the chosen protocol on all six matched settings only after the training diagnostic is fixed. Treat the already-inspected post-2010 period as development evidence, not an independent test.

### Parallel workstream handoff and bounded alternative

- [ ] Collect the clustering/RFE workstream's exact splits, feature recipes, missingness treatment, benchmark definitions and per-country predictions. Record its batch-32 / learning-rate-0.001 changes and whether a removed holdout ever influenced choices. Existing validation is enough for tuning only if it remains separate from final evaluation.
- [ ] Try one small, predefined XGBoost comparison after the training check. Use identical origin-time inputs, target maturity, policy masks and forecast support; tune before 2010. Keep the attempt bounded regardless of its sign.
- [ ] Present the complete country table. If showing five examples, select them by a stated validation-only rule or label test-selected examples as illustrative. Do not remove test outliers to create a primary positive result.
- [ ] Combine workstreams for the Thursday meeting, separating completed results, team-reported results and planned experiments. Keep sample-specific metrics separate until reconciled.
- [ ] Archive the Fed-feature negative result, including both evaluation periods and the frozen feature definition. No further Fed-feature search is planned.

## Evidence and deliverables

- [Four-page deeper-network results](deep_neural_2026-12-01.md); PDF: `output/pdf/fx_deep_neural_2026-12-01.pdf`.
- [Cached-results notebook](../../notebooks/06_deeper_network_results.ipynb).
- [Follow-up reproduction guide](deep_neural_reproduction.md).
- Core metadata: `reports/forecasting/neural_project_2026-12-01/inputs.parquet`, each case's `calibration.json` and `fits.json`, plus `summary.csv` and `scored_support.csv`.
- Follow-up evidence: `reports/forecasting/deep_neural_2026-12-01/manifest.json` and its matched scores.
- [Original meeting report](ta_meeting_blend_2026-12-01.md) documents the Argentina scoring sensitivity.

The clustering/RFE and Fed findings above come from the supplied meeting notes. Their underlying teammate outputs were not independently audited in this reconciliation.
