# Clustering: what the new checks show

30 November 2026 · Three-month forecasts · 39 currencies · 4,172 matched observations

**Result:** fitting groups with a shared selected feature list lowers RMSE from
4.765 to **4.737**. It still trails the simple currency-mean forecast
(**4.707**). The primary result does not establish a forecasting advantage over that benchmark.

![Matched primary forecast errors](assets/clustering_iteration_2026-11-30_primary.png)

## What changed—and what we can attribute to it

The earlier comparison mixed two choices: fitting a model for each group and
letting each group select its own predictors. We added one model: **use the same
ten predictors selected for the pooled model, then fit separate group models**.
The feature lists are recovered independently at each historical fit date.
Group-specific scaling and separately tuned penalties remain part of this procedure.

The new model improves on pooled selection in **3/3 periods**. Its aggregate
RMSE difference is -0.028; the conditional 95% time-block
interval is [-0.076, +0.023], including zero.
With all 43 predictor types, grouped and pooled RMSE are nearly identical
(4.783 versus 4.783). Selecting a different ten for each
group scores 4.759, worse than sharing the selected list. More local selection has not helped here.

## Stability: predictions can be steady while explanations move

![Window sensitivity and group stability](assets/clustering_iteration_2026-11-30_robustness.png)

| Check | Observed result | Meaning |
| --- | --- | --- |
| Rebuild groups and refit Ridge, ten seeds | RMSE 4.735–4.741 at 5% noise; 4.734–4.744 at 10% | Forecast errors stay close to the clean fit. |
| Refit group memberships, four cutoffs | Mean ARI 0.84–0.98; worst seed 0.66 | Some group assignments change; groups are not fixed economic truths. |
| Rerun full 43-to-10 selection at the first development refit | Both 10% noise seeds retain 8/10 predictors; Jaccard 0.67 | Similar errors do not establish a unique feature explanation. Two seeds are a limited diagnostic. |
| Delay announcement availability by one month | RMSE 4.825, versus 4.822 without extra delay | Policy additions still fail to improve this comparison. |

The 18-month sensitivity scores **4.691**, below the mean benchmark's
4.707; its MAE remains worse (3.521 versus 3.514).
This is a candidate for a future fixed test, not a replacement for the primary
nine-month specification after inspecting results. All 6/12/18-month outcomes are exported.

Routing refits keep the saved feature lists, rebuild peer context, and retune
Ridge after training-input noise. The two selection refits hold the clean
memberships and penalty fixed. These are **separate component checks**, not a
complete joint RFE-pipeline simulation or coherent primitive-data simulation.

## What this supports next

Keep the simple mean as the primary benchmark and retain shared selection plus
group fitting as the strongest learned candidate in the matched primary table.
Record the longer-window candidate before collecting genuinely unseen outcomes;
do not use these results to justify a neural-model search.

The client literature supplies the rationale: interactions and shrinkage
([Filippou et al., 2021](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf)),
strong simple benchmarks and currency-specific evaluation
([Cheung et al., 2019](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf)),
and careful forecast-comparison inference
([Clark–West, 2007](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf)).
This remains an adaptation using revised data and previously inspected periods.
Six-month paired block intervals condition on fitted models; no automatic
Clark–West significance or carry-trade profitability is claimed.

**Verification:** 38 relevant tests passed; optional DTW was deselected.
Both prior bundles, four clean partitions, correlation flags, and announcement
encodings were verified. Prior pooled-selection and announcement forecasts
reproduce within 1e-10. No new data was downloaded. See the
[independent review](clustering_iteration_review_2026-11-30.md),
[feature audit](../data/feature_iteration_audit_2026-11-30.md),
[frozen specification](../../config/clustering_iteration.json),
[full results](../../reports/forecasting/clustering_iteration_2026-11-30/aggregate_summary.csv)
and [run instructions](clustering_iteration_reproduction.md).
