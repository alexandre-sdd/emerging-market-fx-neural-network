# Forecast diagnostics checkpoint

30 November 2026. User requested: run, report from different angles, rerun where
needed, then move to the next action. Previous work is the starting point.

- Starting backup: `/private/tmp/fx-diagnostics-start-20261130-qqxph36f` (69 files).
- Existing models/reports/notebook edits must remain intact.
- Cached 18-month result wins 9/39 currency comparisons against the training
  mean; its Argentina improvement exceeds the net aggregate improvement.
- Frozen next steps: `config/forecast_diagnostics.json`.
- Round 1: dated 18-month RFE selection rerun and matched pooled/grouped fits.
- If its predefined gate fails, round 2: tune a convex blend with the currency
  training mean, using preceding tuning blocks only.
- Analyze period, currency, losses, tails, volatility, direction, bias, selection,
  leave-one-currency-out scoring and dependence-aware intervals.
- Completion is evidence and review, not continued searching for a win.

## Completed state

Both rounds and all analysis angles are executed. The new 18-month selector
scores 4.699 RMSE / 3.530 MAE; the mean blend scores 4.695 / 3.525. Each improves
only 12/39 currencies; both fail the broad progression criteria. Omitting
Argentina's score reverses their small aggregate RMSE gains. The mean remains
the broad benchmark; no further model search was initiated.

Deliverables:
- `docs/reports/forecast_diagnostics_2026-11-30.md`: detailed analysis.
- `output/pdf/fx_forecast_diagnostics_2026-11-30.pdf`: two pages, rendered and inspected.
- `docs/reports/forecast_diagnostics_reproduction.md`: full and cached-analysis commands.
- `docs/reports/forecast_diagnostics_review_2026-11-30.md`: independent review.
- `docs/reports/forecast_diagnostics_ledger_2026-11-30.md`: questions, outcomes and decisions.
- `reports/forecasting/forecast_diagnostics_2026-11-30/manifest.json`: 17 hashed outputs.

46 relevant tests pass; optional DTW integration excluded. Review found one
export collision, corrected by separating subgroup summaries from row labels.
Verified cached forecasts were reanalyzed with zero refits. The original fitting
source snapshot and current analysis implementation hashes are distinct.

All required checks are complete, including final hashes and both rendered PDF
pages. Of the 69 starting working files, 67 remain byte-identical; only README
and the shared checklist were intentionally updated. User notebooks and previous
reports remain intact. No commit, push, merge, new input download or venv edit.

Status: completed. No root experiment, test or report process remains running.
Resume from the saved evidence rather than repeating the forest fits. Additional
prospective outcomes and source-vintage work are future research, not unfinished
steps in this frozen sequence.
