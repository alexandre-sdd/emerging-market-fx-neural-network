# FX forecasting: weekly presentation briefing

1 December 2026 | 5 pages | LaTeX report; Seaborn plots

## Page 1: What changed and what we found

Completed monthly forecasts, architecture comparisons and robustness checks on 39 currencies.

- **6/6** Core settings with lowest observed error from no change
- **0/3** Neural designs lowering full-panel average error in any setting

| Existing foundation | Completed this week |
| --- | --- |
| 39-currency panel and dated rules | Audited inputs and sample masks; ran matched monthly forecasts from January 2010. |
| Neural and clustering proposals | Compared three neural designs with five controls; tested policy additions, grouping, windows and noise. |

![Gray: elastic net. Colored: the lowest observed neural error in each setting, selected for display only. Elastic net is below every neural design in all six settings.](assets/ta_briefing_v2_2026-12-01_benchmark.png)

Gray: elastic net. Colored: the lowest observed neural error in each setting, selected for display only. Elastic net is below every neural design in all six settings.

> Positive bars mean more error than no change. Compute each currency's model/RW RMSE ratio, average equally, then report the percentage difference from one. +5% means 5% more error.

The observed ranking is not proof that all networks are statistically worse. Credit-on best-network paired 95% intervals (percentage points) are [−0.18, +3.53] at 1m, [−0.01, +4.68] at 3m and [+0.11, +8.77] at 12m. These are conditional and not selection-adjusted.

39 currencies: 16 advanced, 23 emerging/developing. Targets are LCU/USD log changes; positive means depreciation. Core inputs are past FX changes/volatility, REER, rate/inflation gaps and a broad USD index, plus credit when on. Tuning ends before 2010; revised histories limit real-time validity.

## Page 2: Separate networks usually have more error

Individual networks have the highest observed neural error in five of six settings.

![Network colors stay fixed. Hatched bars: credit off; solid bars: credit on. All values are extra RMSE versus no change.](assets/ta_briefing_2026-12-01_architecture_bars.png)

Network colors stay fixed. Hatched bars: credit off; solid bars: credit on. All values are extra RMSE versus no change.

**Shared:** one common rule across currency rows. **Embedding:** a common rule plus two learned values identifying each currency. **Individual:** a separate model per currency. All use eight tanh hidden units and average three seeded forecasts.

### Credit changes the ranking, not the main conclusion

The original brief requires the on/off check. On adds USD credit stock and annual growth, lagged two quarters, to test information about dollar financing conditions. It is an input comparison, not a causal credit effect.

| 12-month network | Credit off | Credit on |
| --- | --- | --- |
| Shared | +7.2% | +3.6% |
| Embedding | +5.9% | +16.1% |
| Individual | +13.5% | +10.3% |

### No neural average beats no change in either group

| Best network, credit on | 1 month | 3 months | 12 months |
| --- | --- | --- | --- |
| Advanced (16) | +2.9% | +4.1% | +5.4% |
| Emerging/developing (23) | +1.0% | +1.3% | +2.4% |

Small exception among linear models: emerging/developing elastic net at 3m has −0.17% average extra error, with an interval crossing zero. Horizon samples end July 2026 (1m), May 2026 (3m) and August 2025 (12m); they match within each horizon.

## Page 3: A pooled gain can hide broad losses

Three-month shared network with credit: only 5 of 39 currencies improve versus their own no-change forecast.

![Teal: lower RMSE than no change. Orange: equal or higher RMSE. One tile per currency.](assets/ta_briefing_2026-12-01_currencies_sns.png)

Teal: lower RMSE than no change. Orange: equal or higher RMSE. One tile per currency.

- **+2.4%** Mean relative error; currencies count equally
- **−0.7%** Pooled error; volatile currencies have more influence

Omitting Argentina's score changes pooled error to **+1.7%**. Argentina stays in the primary comparison; this changes scoring only, with no refitting.

![Saved 12m, credit-off individual-network calibration; all three seeds. Training loss includes L2; validation MSE does not. Compare trends, not gap sizes.](assets/ta_briefing_v2_2026-12-01_training.png)

Saved 12m, credit-off individual-network calibration; all three seeds. Training loss includes L2; validation MSE does not. Compare trends, not gap sizes.

Training objectives fall, but best validation epochs are 1, 3 and 1; their median fixes the later budget at one epoch. This supports early stopping on that validation period, without establishing adequate capacity or training for later periods. Equal hidden width does not match parameter counts or observations per weight set.

A separate three-month clustering screen shows the same concentration concern: 18-month correlation lookbacks improve only 9–12/39 currencies, raise MAE and lose their mean RMSE advantage when Argentina's score is omitted. Its sample and absolute-error metric differ from the neural run.

## Page 4: What we conclude and do next

A valid negative result, a bounded next experiment and a clear status update.

> These compact models have not established a broad forecasting advantage. Shared weights pool currency observations; they do not jointly use all currencies' histories. The joint-currency neural question remains open.

### One immediate priority

| Next step | Deliverable / rule | Status |
| --- | --- | --- |
| Training-only diagnostic | Tiny-sample learning and bounded capacity/learning-rate checks. Fix the rules first and preserve the current forecast comparison. | Pending |
| Inspect results together | A notebook loads saved forecasts and reproduces the plots without implicit retraining. | Pending |
| Then decide on joint forecasts | One predefined all-currency versus grouped neural comparison, using matched information and a fixed evaluation plan. | Unrun |

### Professor's follow-ups

| Workstream | Current status |
| --- | --- |
| Correlations / noise | Nine-month primary lookback, 6/12/18-month checks, routing noise and limited selector refits completed. These are component checks. |
| Exogenous policies | Reused 42 selected public records across 16 currencies, including 14 in the forecast roster. Coverage is incomplete. |
| Still open | Intervention/independent-vs-Fed moves, IMF/debt and political features, real-time vintages and the joint-currency neural comparison. |

> Meeting decision: agree the training-only diagnostic and the evidence needed to justify a joint-currency experiment next. Previously inspected months remain development evidence.

Keep the seven-page TA-reviewed version as backup for full benchmark tables, uncertainty methods, stopping budgets, seed ranges, parameter counts and equations. Directional accuracy needs its own training-only comparator; forecast errors do not establish trading profitability.

## Page 5: The three networks, in plain language

Reference for questions; the ten-minute presentation remains pages 1–4.

A neural network learns a rule that turns economic inputs into one predicted exchange-rate change. Our three designs differ in how they share that rule across currencies.

| Network | How it learns | Currency identity |
| --- | --- | --- |
| Shared | One network learns from all currencies together. The same rule is applied to every currency. | It receives economic inputs without a currency-name tag. |
| Embedding | One common network also learns two numbers identifying each currency. It can share patterns and treat currencies differently. | The learned currency tag is added to the economic inputs. These numbers are learned, not manually assigned economic labels. |
| Individual | Each currency has its own network, trained on its own rows. EUR and JPY, for example, have separate neural weights. | The currency determines which separate network is used. |

### A concrete example

Imagine EUR and JPY had exactly the same economic inputs. The **shared** network would give the same forecast. The **embedding** network could give different forecasts because their currency tags differ. The **individual** networks could differ because they learned separate rules.

### Depth and width: the exact architecture

**Depth:** one hidden layer. **Width (breadth):** eight neurons in that layer. Each network has two dense transformations: inputs to hidden units, then hidden units to one output. The embedding lookup adds inputs, not a second hidden layer.

| Network | Inputs: credit off / on | Hidden layer | Output |
| --- | --- | --- | --- |
| Shared | 12 / 14 | 1 layer × 8 neurons | 1 predicted change |
| Embedding | 14 / 16, including 2 learned currency values | 1 layer × 8 neurons | 1 predicted change |
| Individual | 12 / 14 per network | 1 layer × 8 neurons per network | 1 per currency; 39 separate networks |

$$
\text{inputs}\ \longrightarrow\ 8\text{ tanh hidden units}\ \longrightarrow\ 1\text{ linear forecast}
$$

The 12 base channels are eight economic inputs plus four availability/carry flags. Credit adds two channels. Embedding adds two more identifying values. Hidden activation is tanh; the output is linear. Each horizon/credit case averages three seeded fits; 39 separate models or three seeds do not make a network deeper.

### And what does 6/6 mean?

> There are three networks, but six forecasting settings: 1-, 3- and 12-month horizons, each with credit off or on. **6/6 means no change had the lowest observed average error in every setting.** It does not refer to the embedding model.

The embedding model was the best neural model in three settings, while still having more average error than no change in all six. For example, at one month with credit, setting no-change error to 100 gives embedding error of about 101.8.

---

Sources: [weekly review and presenter notes](weekly_review_2026-12-01.md), [core results and technical appendix](neural_project_2026-12-01.md), [clustering screen](clustering_iteration_2026-11-30.md), [longer-window diagnostics](forecast_diagnostics_2026-11-30.md), [policy/interaction screen](literature_check_2026-11-30.md). Same frozen forecasts; no refitting.

[Timed delivery notes](ta_meeting_blend_2026-12-01_notes.md) · [Detailed backup](ta_briefing_v2_2026-12-01.md).
