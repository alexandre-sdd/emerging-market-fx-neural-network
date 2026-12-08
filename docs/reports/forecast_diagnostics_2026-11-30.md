# Forecast checks: small average gains, few currencies improve

30 November 2026 | Three-month targets | 39 currencies | 4,172 matched observations

**Decision:** keep the currency training mean as the broad benchmark. The
18-month candidate's lower RMSE is concentrated in a few currencies. Reselecting
features and then blending with the mean do not establish a broad forecasting
improvement. The original nine-month specification remains unchanged.

## 1. Average error and breadth tell different stories

| Procedure | Mean currency RMSE | Mean currency MAE | Currencies beating mean on RMSE |
| --- | ---: | ---: | ---: |
| Currency mean | 4.707 | 3.514 | -- |
| 18m window, previous selection | 4.691 | 3.521 | 9/39 |
| 18m window, reselected pooled | 4.731 | 3.594 | 12/39 |
| 18m window, reselected grouped | 4.699 | 3.530 | 12/39 |
| 18m window, grouped + mean blend | 4.695 | 3.525 | 12/39 |

Lower error is better. The original 18-month result wins only **9/39**
currencies. Its median currency RMSE change is **+0.029**,
and median relative RMSE skill is **-0.87%**
(positive skill means improvement). Equal weighting of currency RMSEs still
allows a large absolute change in one volatile currency to dominate the average.

![Country-score concentration](assets/forecast_diagnostics_2026-11-30_concentration.png)

Argentina's own RMSE falls by
1.717;
its contribution to the equal-currency average is
-0.044,
larger than the overall -0.016 gain. Omitting its score
changes the original result from -0.016 to **+0.029** versus
the mean. The reselected and blended candidates also turn worse without that
score (+0.035 and +0.031). These are scoring sensitivities:
models were not retrained without Argentina, and no currency is removed from the
primary comparison.

## 2. Rerun the selector at 18 months, then take the next action

The earlier sensitivity retained feature lists chosen with nine-month inputs.
We reran the unchanged 43-to-10 recursive feature elimination procedure at all
four historical fit cutoffs using 18-month correlations and flags. Pooled and
grouped Ridge share the new dated lists, while each tunes its penalty using the
preceding tuning period. The grouped rerun scores **4.699**,
slightly worse than the original 18-month sensitivity. Feature-list Jaccard
overlap with the nine-month lists is 1.00, 0.82, 0.54, 0.82
across the four cutoffs. No announcement field survives this selector; that is
a result for this selection criterion and coverage, not a claim that policy is irrelevant.

The rerun fails the predefined progression gate: MAE is worse, only
**12/39** currencies improve, and both paired uncertainty
intervals cross zero. It improves RMSE in 2/3 periods.

The next action was therefore **shrink the grouped forecast toward the currency
training mean**, rather than add neural complexity. Joint tuning selected model
weights **1.00, 0.50, 0.50** across the three folds, from a
fixed five-weight grid. All weights and penalties use the preceding tuning
block only. The blend scores 4.695 RMSE but
3.525 MAE and wins 12/39 currencies; it still fails the same broad criteria.

![Period-specific errors](assets/forecast_diagnostics_2026-11-30_periods.png)

The latest period favors the mean on both RMSE and MAE for all three grouped
18-month candidates. These previously inspected periods are development
evidence; none is a newly untouched holdout.

## 3. Volatile origins and large realized moves

Differences below are candidate minus mean RMSE; negative is better. The same
rows are compared within each stratum. Strata have different currency coverage,
so their RMSEs do not decompose the full-sample mean by a simple weighted sum.

| Diagnostic stratum | Observations / currencies | Reselected grouped | Mean blend |
| --- | ---: | ---: | ---: |
| High origin volatility | 645 / 27 | -0.027 | +0.091 |
| Other origin volatility | 3527 / 39 | -0.014 | -0.029 |
| Large realized moves (ex post) | 282 / 38 | -0.007 | -0.067 |
| Other realized moves | 3890 / 39 | +0.048 | +0.051 |

High volatility means origin-month volatility above that currency's training
80th percentile. Large moves exceed its training 90th percentile of absolute
targets; **this is an ex-post diagnostic, never a predictor**. Benefits for
large moves coexist with worse scores for ordinary moves. Blending helps some
losses while worsening the high-origin-volatility subset.

## 4. Other angles and uncertainty

- **Weighting:** pooled RMSE is 5.480 for the mean,
  5.384 for the rerun and 5.378 for the blend.
  This emphasizes large squared errors; it does not imply broader currency skill.
- **Direction:** the mean gets 52.1% correct,
  versus 53.3% reselected and
  53.8% blended. All three have
  4171 nonzero scored signals here. No independent-row significance is claimed.
- **Bias and amplitude:** pooled actual-minus-prediction bias changes from
  +0.372 for the mean to -0.078 for the blend.
  Prediction SD divided by actual SD changes from 0.15
  to 0.24. These describe calibration, not a newly validated trading signal.
- **Dependence:** the original 18-month RMSE difference has conditional intervals
  [-0.113, +0.085]
  using six-month blocks and [-0.125, +0.081]
  using twelve-month blocks. The blend's intervals are
  [-0.101, +0.077] and
  [-0.114, +0.070].
  All cross zero. Blocks are synchronized across currencies/models within each
  fold and condition on fitted predictions; they do not correct all prior model searching.

The largest original improvements are ARS, NZD, TRY; the largest
losses are COP, CAD, RUB. Full per-currency results and all
leave-one-currency-out scoring checks are exported, not selected for a favorable headline.

## Decision and verification

The bounded sequence is complete: diagnose the apparent gain, rerun selection,
then test baseline anchoring. No further historical search or neural escalation
is justified by this run. A next research test needs a recorded specification
and genuinely new outcomes; the missing real-time vintages and incomplete policy
ledger remain material data limitations. The client's
[literature mapping](../data/client_literature_bridge.md) remains the methodological reference.

**46 relevant tests passed**; optional DTW was excluded. Inputs, fitted
implementation and outputs are hashed. The original currency-mean forecasts replay within 1e-10;
forecasts use identical untrimmed targets, mature training labels and dated
selectors. Review caught a subgroup-export filename collision. We corrected
the export and regenerated diagnostics from verified saved forecasts without
repeating fits; the exact original fitting source is archived in the result bundle.

[Frozen specification](../../config/forecast_diagnostics.json) |
[Reproduction](forecast_diagnostics_reproduction.md) |
[Independent review](forecast_diagnostics_review_2026-11-30.md) |
[All scores](../../reports/forecasting/forecast_diagnostics_2026-11-30/aggregate.csv)
