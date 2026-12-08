# FX forecasting: weekly presentation briefing

1 December 2026 | 7 pages | LaTeX report; Seaborn plots

## Page 1: No broad forecasting gain established

30 November–1 December: policy and clustering checks, followed by the core neural experiment. The chart below shows the neural result.

- **6/6** Core experiment: full-panel comparisons led by no change
- **0/3** Neural designs beating it in any full-panel comparison

![Best neural design in each case. Positive bars mean higher error than no change. Colors identify the network consistently across charts.](assets/ta_briefing_2026-12-01_best_network_bars.png)

Best neural design in each case. Positive bars mean higher error than no change. Colors identify the network consistently across charts.

> **Neural scoring rule:** compute each currency's model RMSE / no-change RMSE, average the ratios equally, then express the difference from 1 as a percentage. +5% means 5% more error.

| Work reviewed | Finding |
| --- | --- |
| Policy / interactions | Dated policy additions and two stress interactions did not lower average error against their matched controls. |
| Clustering / features | Shared selection plus grouped Ridge improves on pooled Ridge, but not the historical mean. Longer-window gains depend on a few currencies. |
| Core neural models | No change leads all six full-panel comparisons. No neural design lowers average normalized error in either economy group. |

Two different experiments: the feature screen uses three-month block forecasts from 2017 and mean absolute currency RMSE; the neural run uses monthly expanding fits from 2010 and mean currency RMSE ratios. Compare models within each experiment.

## Page 2: What we did, step by step

From the currency panel to monthly forecasts: the completed work behind the results.

### 1. Reused and audited the monthly dataset

Used existing FX and macro histories for 39 currencies: 16 advanced and 23 emerging/developing. Retained USD-peg and dated Argentina/China/Malaysia exclusions. Built 1-, 3- and 12-month targets within uninterrupted FX histories. No new predictor data was collected this week.

### 2. Lagged inputs and handled missing data

Used past FX changes and volatility, the REER gap, rate and inflation gaps, and the broad USD index. Applied fixed reference lags to macro inputs and a two-quarter lag to USD credit. Filled missing values from training data and kept availability flags.

### 3. Compared baselines and three network designs

Compared five baseline procedures with shared, embedding and individual networks. All networks used identical inputs, with credit on and off. Pre-2010 validation selected penalties and training epochs; neural forecasts average three preselected seeds.

### 4. Replayed each month from January 2010

At each forecast date, trained only on rows whose outcomes were already complete. Refit preprocessing and models on the expanding past, then predicted forward. Every procedure and credit mode uses matched training and scoring rows.

### 5. Scored results and checked the interpretation

Compared errors, correct directions and currency wins across six horizon/credit settings, separately for advanced and emerging/developing currencies. Added paired time-block intervals, overlap-aware Clark-West diagnostics, seed comparisons and a scoring-only Argentina omission.

![Three-month example: the January forecast uses completed outcomes; its own April outcome is scored later.](assets/neural_project_2026-12-01_target_timeline.png)

Three-month example: the January forecast uses completed outcomes; its own April outcome is scored later.

> **What this run establishes:** a checked comparison of the original economic inputs and compact models. 51 focused checks passed. Clustering, RFE and retrospective regime labels are excluded; revised BIS histories make this a historical simulation.

| Professor's follow-ups | Status |
| --- | --- |
| Windows / noise | Nine-month primary correlations; 6/12/18-month checks. Routing and limited selector noise refits completed separately. |
| Exogenous policies | Reused 42 public records across 16 currencies (14 in the forecast roster). Coverage remains incomplete. |
| Still open | Intervention/independent-vs-Fed moves, IMF/debt and political features; real-time vintages; joint-currency neural comparison. |

## Page 3: Separate networks usually perform worse

Separate currency networks have the highest error among the three neural designs in 5 of 6 comparisons.

![Extra error vs no change. Network colors stay fixed. Hatched bars: credit off; solid bars: credit on. Same scale in every panel.](assets/ta_briefing_2026-12-01_architecture_bars.png)

Extra error vs no change. Network colors stay fixed. Hatched bars: credit off; solid bars: credit on. Same scale in every panel.

**Shared:** one rule for all currencies. **Embedding:** a common rule plus two learned values per currency. **Individual:** a separate model per currency. All use eight tanh hidden units; forecasts average three preselected seeds.

### Neither economy group shows a neural win

| Best network, credit on | 1 month | 3 months | 12 months |
| --- | --- | --- | --- |
| Advanced (16) | +2.9% | +4.1% | +5.4% |
| Emerging/developing (23) | +1.0% | +1.3% | +2.4% |

A small linear exception is emerging/developing elastic net at three months with credit: **0.17% lower average error**. Its paired 95% interval [-2.40, +2.16] percentage points crosses zero. The historical mean also has tiny short-horizon gains in this group.

> **Scope of the result:** these compact configurations did not beat no change on average. At twelve months without credit, pre-2010 validation selected only one training epoch for the individual networks. This does not rule out better neural configurations.

## Page 4: Credit helps some models and hurts others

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

## Page 5: Longer-window gains are concentrated

Separate three-month development screen: 4,172 matched currency-month observations in three blocks from 2017 to 2026.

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

## Page 6: A pooled gain can hide broad losses

Three-month shared network with credit: only 5 of 39 currencies have lower error than their own no-change forecast.

![Teal: lower RMSE. Orange: equal or higher RMSE. Each tile is one currency.](assets/ta_briefing_2026-12-01_currencies_sns.png)

Teal: lower RMSE. Orange: equal or higher RMSE. Each tile is one currency.

- **+2.4%** Mean relative error; equal currency weights
- **+2.9%** Median relative error; typical currency

- **-0.7%** Pooled error; all forecast rows
- **+1.7%** Pooled error after excluding Argentina's score

Pooled errors give more weight to currencies with bigger moves. The small pooled win depends on Argentina; it does not describe most currencies. Argentina remains in the primary results. This omission changes scoring only; the forecasts are unchanged.

> **Direction is a different question:** twelve-month elastic net with credit gets 60.9% of signs right (4,424/7,260), yet has 1.8% more average error. No change predicts zero, so it has no direction score.

### Recommended next decisions

**1. Keep the negative core result.** Report the tested compact models, matched samples, group exceptions and uncertainty. A random walk that wins is a valid project outcome.

**2. Resolve the architecture question.** If clustering is meant to improve joint forecasts, predefine one synchronized all-currency versus grouped comparison. Use training-only learning curves to check the capacity and training budget first.

**3. Fix timing and evaluation before adding features.** Complete dated policy coverage and document release availability. Previously inspected historical months are development evidence; agree genuinely new outcomes for confirmation.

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
