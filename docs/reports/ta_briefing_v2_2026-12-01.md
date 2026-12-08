# FX forecasting: weekly presentation briefing

1 December 2026 | 7 pages | LaTeX report; Seaborn plots

## Page 1: Progress: what is now complete

Existing foundations, completed work and the remaining deep-learning question.

| Existing foundation | Completed 30 Nov–1 Dec | Current decision |
| --- | --- | --- |
| 39-currency dataset and dated input rules | Pinned and audited inputs; matched monthly evaluation at 1, 3 and 12 months. | Use existing histories; real-time vintages remain unavailable. |
| Feature, policy and clustering proposals | Isolated policy/interaction tests; common-feature group fits; noise, lookback and concentration checks. | No broad advantage established; keep the primary nine-month correlation lookback. |
| Shared, embedding and individual network designs | Executed three networks and five controls in six horizon/credit settings. | No change has lowest observed full-panel error; elastic net is below every network. |
| Synchronized multi-currency loader | Clarified the distinction from scalar row-wise training. | Joint-currency neural comparison remains unrun. |

### What is predicted?

$$
y^{(h)}_{i,t}=100\log\!\left(\frac{S_{i,t+h}}{S_{i,t}}\right),\qquad h\in\{1,3,12\}
$$

S is local currency per USD. A positive target means local-currency depreciation. No change forecasts zero. The research forecast is made at month end, with fixed macro-reference lags and credit lagged two quarters.

Inputs are trailing FX changes (1, 3 and 12 months), twelve-month volatility, the REER gap, rate/inflation gaps versus the US and the broad USD index. Credit on adds stock and growth. With four availability flags, networks receive 12 input channels without credit or 14 with it; embeddings add two learned values.

| Horizon | Monthly origins | Rows per model | Last forecast origin |
| --- | --- | --- | --- |
| 1 month | 199 | 7,715 | 2026-07 |
| 3 months | 197 | 7,633 | 2026-05 |
| 12 months | 188 | 7,260 | 2025-08 |

All horizons start January 2010; last outcomes use the August 2026 snapshot. Samples match within a horizon and between credit modes, not across horizons. All 39 currencies eventually enter; each retained currency needs at least 36 mature training rows.

> Shared and embedding networks share weights across currency rows; individual networks do not. None receives all currencies' histories jointly. A joint-currency or cluster-conditioned neural model is a separate, still-open experiment.

## Page 2: Elastic net has lower observed error

In all six settings, the regularized linear model is below every compact neural network on the primary score.

![Gray bars: elastic net. Colored bars: the lowest observed neural error, selected only for display. No architecture is selected for deployment from these rankings.](assets/ta_briefing_v2_2026-12-01_benchmark.png)

Gray bars: elastic net. Colored bars: the lowest observed neural error, selected only for display. No architecture is selected for deployment from these rankings.

All values below are extra RMSE versus no change: 100 × (mean currency model/RW RMSE ratio − 1). Zero is the same error; positive is worse. This is a descriptive ranking, not a formal claim of statistical inferiority. AR is direct by horizon; the Taylor proxy lacks an output gap.

| Model | 1m off | 1m on | 3m off | 3m on | 12m off | 12m on |
| --- | --- | --- | --- | --- | --- | --- |
| Random walk | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| Direct AR | +0.9% | +0.9% | +1.8% | +1.8% | +8.3% | +8.3% |
| Taylor proxy | +1.5% | +1.5% | +4.5% | +4.5% | +14.2% | +14.2% |
| Elastic net | +0.7% | +0.3% | +0.4% | +0.6% | +3.2% | +1.8% |
| Currency mean | +0.2% | +0.2% | +0.7% | +0.7% | +4.5% | +4.5% |
| Shared | +1.7% | +1.9% | +2.7% | +2.4% | +7.2% | +3.6% |
| Embedding | +1.6% | +1.8% | +1.4% | +2.9% | +5.9% | +16.1% |
| Individual | +2.7% | +2.9% | +4.0% | +5.0% | +13.5% | +10.3% |

### Primary uncertainty: best observed network, credit on

| Horizon | Network | Extra RMSE | Paired 95% interval (pp) |
| --- | --- | --- | --- |
| 1m | Embedding | +1.8% | [-0.18, +3.53] |
| 3m | Shared | +2.4% | [-0.01, +4.68] |
| 12m | Shared | +3.6% | [+0.11, +8.77] |

Intervals resample 12-month calendar blocks, conditional on saved fits. They are not adjusted for choosing the displayed best network or multiple comparisons. One-/three-month intervals cross zero; do not describe all neural losses as statistically established.

No neural average score is below no change in either economy group. Emerging/developing elastic net at three months has a small −0.17% point estimate, with an interval crossing zero. The 54 neural group summaries are correlated, not 54 independent experiments.

## Page 3: Early stopping needs interpretation

Recovered from saved pre-2010 calibration histories; no forecasts were refitted.

![Flagged case: twelve-month individual networks, credit off; all three seeds. Markers show each seed's best validation epoch. Training loss includes L2; validation MSE does not. Training is logged before the update, validation after it; compare trends, not gap sizes.](assets/ta_briefing_v2_2026-12-01_training.png)

Flagged case: twelve-month individual networks, credit off; all three seeds. Markers show each seed's best validation epoch. Training loss includes L2; validation MSE does not. Training is logged before the update, validation after it; compare trends, not gap sizes.

Individual-network training objectives fall, while validation favors epochs 1, 3 and 1. Their median fixes the later training budget at one epoch. This supports early stopping on that validation period; it does not by itself prove an optimization bug or adequate capacity for later periods.

| Setting | Shared epochs | Embed. epochs | Indiv. epochs | Calib. train rows / currencies |
| --- | --- | --- | --- | --- |
| 1m / off | 12 | 10 | 13 | 2,772 / 37 |
| 1m / on | 19 | 24 | 15 | 2,772 / 37 |
| 3m / off | 11 | 8 | 9 | 2,698 / 37 |
| 3m / on | 13 | 26 | 9 | 2,698 / 37 |
| 12m / off | 9 | 6 | 1 | 2,331 / 36 |
| 12m / on | 15 | 4 | 8 | 2,331 / 36 |

Boundary audit: 7/54 seed calibrations select epoch 1; 0/54 select the maximum 80. Validation targets end during 2008–2009. These are calibration diagnostics, not independent performance tests.

| Architecture | Parameters off / on | What is shared |
| --- | --- | --- |
| Shared | 113 / 129 | One weight set across currency rows. |
| Embedding | 207 / 223 | Common weights plus two learned values per currency. |
| Individual | 113 / 129 per currency | No neural weights shared: 4,407 / 5,031 over the full roster. |

Identical inputs and hidden width do not match capacity or data per weight set. Counts refer to full-roster storage. Twelve-month calibration has 2,331 rows across 36 currencies, with overlapping outcomes and common shocks. Epoch selection uses currency-balanced MSE, not the headline RMSE-ratio metric.

Seed sensitivity: at three months with credit, standalone shared-net extra error ranges from 5.1% to 10.1%; the primary prediction ensemble is 2.4%. Averaging predictions is not best-seed selection. Three seeds are a limited sensitivity check.

## Page 4: Credit effects depend on the model

Adding two lagged credit inputs changes the fitted procedure. The broad dollar index stays in both versions.

**Why test credit?** The original project brief explicitly asks for forecasts with and without dollar credit. The intended signal is global dollar financing conditions; the on/off test checks whether that information improves predictions beyond the other inputs. The main goal remains beating no change.

![Left of zero: credit helps. Right of zero: credit hurts. Lines are paired 95% intervals from 300 resamples of 12-month calendar blocks.](assets/ta_briefing_2026-12-01_credit_intervals_sns.png)

Left of zero: credit helps. Right of zero: credit hurts. Lines are paired 95% intervals from 300 resamples of 12-month calendar blocks.

| 12-month network | Error without credit | Error with credit | Change |
| --- | --- | --- | --- |
| Shared | +7.2% | +3.6% | -3.6 pp |
| Embedding | +5.9% | +16.1% | +10.1 pp |
| Individual | +13.5% | +10.3% | -3.2 pp |

> **Concrete example:** the shared network falls from 7.2% extra error to 3.6% extra error. Credit helps that fit, but it still loses to no change and its interval crosses zero.

At twelve months, the individual-network interval lies below zero and the embedding interval lies above zero. At one and three months, every displayed interval crosses zero. There is no consistent credit benefit across architectures and horizons.

Intervals condition on saved forecasts; they do not include the uncertainty of refitting models. Each credit mode has its own pre-2010 calibration. This is a historical simulation using revised BIS data.

Clark-West uses calendar-aware HAC for overlapping outcomes, with a 12-month lag sensitivity. Approximate nominal references apply only to the nested AR/Taylor regressions; neural and elastic-net statistics are descriptive.

## Page 5: Longer lookbacks do not give a broad gain

Separate three-month forecast screen: 9m and 18m refer to the correlation lookback, not the forecast horizon.

![Change in mean currency RMSE versus the historical mean, in log-percentage-point units. Negative is better. Omitting Argentina changes scoring only; every fit retains it.](assets/ta_briefing_2026-12-01_weekly_concentration.png)

Change in mean currency RMSE versus the historical mean, in log-percentage-point units. Negative is better. Omitting Argentina changes scoring only; every fit retains it.

| Procedure | RMSE | MAE | Wins vs mean |
| --- | --- | --- | --- |
| Historical mean | 4.707 | 3.514 | -- |
| 9m grouped | 4.737 | 3.552 | 5/39 |
| 18m sensitivity | 4.691 | 3.521 | 9/39 |
| 18m reselected | 4.699 | 3.530 | 12/39 |
| 18m mean blend | 4.695 | 3.525 | 12/39 |

**Primary grouping check:** shared feature selection plus grouped Ridge lowers RMSE versus pooled selection by 0.028, but its paired interval [-0.076, +0.023] crosses zero. It still trails the historical mean.

**Longer windows:** the 18-month candidates lower average RMSE slightly, but raise MAE, improve only 9–12 of 39 currencies, and lose the RMSE advantage when Argentina's score is omitted. Do not replace the nine-month primary specification after inspecting these results.

Routing-noise refits range from 4.734 to 4.744 RMSE. Two separate selector refits retain 8/10 features each. Stable forecast error does not establish a unique feature explanation or full-pipeline robustness.

> **Still unanswered:** grouped scalar Ridge does not test joint-currency neural forecasting. The current shared network pools weights across currency rows; it does not receive the full panel of other currencies' histories. The synchronized multi-output handoff remains untested.

This screen uses the mean of currency-specific RMSEs, in log-percentage-point units, on 4,172 observations in three blocks from 2017. Its absolute RMSEs are not comparable with the normalized percentages in the core neural run.

## Page 6: Broad gains remain unconfirmed

Three-month shared network with credit: only 5 of 39 currencies have lower error than their own no-change forecast.

![Teal: lower RMSE. Orange: equal or higher RMSE. Each tile is one currency.](assets/ta_briefing_2026-12-01_currencies_sns.png)

Teal: lower RMSE. Orange: equal or higher RMSE. Each tile is one currency.

- **+2.4%** Mean relative error; equal currency weights
- **+2.9%** Median relative error; typical currency

- **-0.7%** Pooled error; all forecast rows
- **+1.7%** Pooled error after excluding Argentina's score

Pooled errors give more weight to currencies with bigger moves. The small pooled win depends on Argentina; it does not describe most currencies. Argentina remains in the primary results. This omission changes scoring only; the forecasts are unchanged.

> Direction check: twelve-month elastic net with credit gets 60.9% of signs right but has 1.8% more average error than no change. A training-only historical-sign comparator has not yet been evaluated; 50% alone is not an adequate reference.

### One immediate priority: training-only diagnostics

| Next deliverable | Evaluation rule | Status |
| --- | --- | --- |
| Tiny-sample and bounded capacity/budget checks | Use training/validation outcomes only; predefine loss tolerance and settings. Keep the published forecast comparison fixed. | Pending |
| Decision on joint-currency modeling | After training checks, specify one all-currency versus grouped model with matched information and a fixed evaluation plan. | Unrun |
| Inspectable results notebook | Load saved forecasts and reproduce benchmark, training and currency-level plots; no implicit retraining. | Pending |

Saved histories provide convergence evidence, not a complete tiny-batch or learning-rate/capacity audit. If a joint model is pursued, previously inspected historical periods remain development evidence. Release-time policy coverage and genuinely new outcomes are still needed for stronger confirmation.

## Page 7: What the model labels mean

Plain-language definitions, architecture and formulas. Each design is tested with and without USD credit.

### Credit on / off: which information enters?

**Off:** use the original economic inputs, excluding USD credit. **On:** add the log USD credit stock and its annual growth, both lagged two quarters. Other inputs and training/scoring rows stay the same; refit and calibrate each version. Off means credit information is omitted, not that credit is zero.

$$
\mathbf{x}^{\mathrm{on}}_{it}=\left[\mathbf{x}^{\mathrm{off}}_{it},\ \log C_{q-2},\ 100\log\!\left(\frac{C_{q-2}}{C_{q-6}}\right)\right]
$$

C is the USD credit stock; q is the quarter containing the forecast month. The second credit input compares the lagged stock with its value four quarters earlier. Brackets mean join the inputs.

### Shared network: one rule learned across currencies

All currencies contribute training data to one network. It receives economic inputs without a currency ID. Identical inputs therefore produce identical predictions, regardless of the currency name.

$$
\widehat y^{(h)}_{it}=f_{\theta}(\mathbf{x}_{it})
$$

### Embedding network: one rule plus currency identity

One common network also receives two learned numbers for each currency. This lets it treat currencies differently while learning from the whole panel. The two numbers are learned from training data, not preset economic labels.

$$
\widehat y^{(h)}_{it}=f_{\theta}([\mathbf{x}_{it},\mathbf e_i]),\qquad \mathbf e_i\in\mathbb R^2
$$

### Individual networks: a separate rule for each currency

Each currency's network learns from that currency's own training rows. Neural weights are not shared. The networks still use the common preprocessing and training-budget rules described earlier.

$$
\widehat y^{(h)}_{it}=f_{\theta_i}(\mathbf{x}_{it})
$$

### Inside each network: eight hidden units

$$
\text{inputs }\mathbf z\ \longrightarrow\ 8\text{ tanh units}\ \longrightarrow\ 1\text{ linear forecast}
$$

$$
f(\mathbf z)=b_{\mathrm{out}}+\mathbf w_{\mathrm{out}}^{\mathsf T}\tanh(W\mathbf z+\mathbf b_{\mathrm{hidden}})
$$

i = currency; t = forecast month; h = 1, 3 or 12 months. x = economic inputs; theta = learned weights; e_i = currency embedding. T means transpose. Formulas describe a single fit in scaled target units; forecasts are converted back and averaged across three seeds. Each horizon and credit mode has its own fitted models.

$$
r_i=\frac{\mathrm{RMSE}_{i,\mathrm{model}}}{\mathrm{RMSE}_{i,\mathrm{RW}}},\quad E(\%)=100\,\overline{(r_i-1)},\quad \overline{R^2_{\mathrm{OOS}}}(\%)=100\,\overline{(1-r_i^2)}
$$

The error metric is lower-is-better; out-of-sample R-squared against no change is higher-is-better. Compute R-squared separately for each currency before averaging. Do not square the average RMSE ratio.

---

Sources: [weekly review and presenter notes](weekly_review_2026-12-01.md), [core results and technical appendix](neural_project_2026-12-01.md), [clustering screen](clustering_iteration_2026-11-30.md), [longer-window diagnostics](forecast_diagnostics_2026-11-30.md), [policy/interaction screen](literature_check_2026-11-30.md). Same frozen forecasts; no refitting.

[TA feedback response table](ta_feedback_response_2026-12-01.md).
