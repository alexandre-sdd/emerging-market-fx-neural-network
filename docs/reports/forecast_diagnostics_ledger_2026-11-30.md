# Two-round diagnostics ledger

30 November 2026. The specification was saved before the new model scoring in
`config/forecast_diagnostics.json`. No new data or unseen holdout was introduced.

| Stage | Action | Evidence and decision |
| --- | --- | --- |
| Diagnose previous 18-month sensitivity | Score by currency, period, relative skill, loss weighting, tails, volatility, direction, bias and score omissions | RMSE 4.691 versus mean 4.707, but only 9/39 wins. Omitting Argentina's score changes the difference from -0.016 to +0.029. Primary scores retain all currencies. |
| Rerun selection | Rebuild 18-month context and rerun original pooled 43-to-10 RFE at four dated cutoffs; compare pooled and grouped fits with shared dated lists | Grouped RMSE 4.699, MAE 3.530 versus mean 3.514; 12/39 currency wins and 2/3 fold RMSE wins. Uncertainty crosses zero under both six- and twelve-month blocks. Frozen progression gate fails. |
| Move to next predefined action | Tune a convex blend of grouped forecast and currency training mean on preceding tuning periods only | Learned weights 1.00, 0.50, 0.50; RMSE 4.695, MAE 3.525; 12/39 wins. Its mean-relative advantage also reverses without Argentina's score. Broad criteria still fail. |
| Review and refresh | Separate subgroup metrics from raw row labels after a filename collision; reanalyze verified forecasts | No repeated fits. Exact fitting source is archived; current analysis code and original fitting source are hashed separately. Independent review cleared chronology, outputs and interpretation. |
| Report | Detailed Markdown and two-page PDF, two charts and all diagnostic tables | Both final rendered PDF pages visually checked; no overlap or clipped content. 46 relevant tests pass; optional DTW integration excluded. |

Completion means a correct, reviewable answer to these bounded questions. It does
not require a favorable result. No neural-model search was started. A future
recorded challenger needs genuinely new outcomes; historical model search is not
a substitute. The original nine-month experiment remains unchanged.

The fit stage took approximately 162 seconds. Feature selection was reused across
fold roles at identical cutoffs. The export correction regenerated analysis from
saved predictions with zero refits. No model-provider token usage total is
claimed.

Starting backup: `/private/tmp/fx-diagnostics-start-20261130-qqxph36f`.
Of 69 existing working files, 67 remain byte-for-byte unchanged; README and the
shared checklist were intentionally updated. User notebook edits and prior report
sources are preserved. No commit, push, merge, source download or original-venv
edit was performed.

[Analysis](forecast_diagnostics_2026-11-30.md) |
[Commands](forecast_diagnostics_reproduction.md) |
[Review](forecast_diagnostics_review_2026-11-30.md)
