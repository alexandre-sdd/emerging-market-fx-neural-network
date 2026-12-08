# Core neural forecasting experiment ledger

1 December 2026. The user requested the original project's neural comparison,
including an acceptable negative result. This authorizes the neural experiment
independently of the earlier clustering feature-screen gate.

The specification in `config/neural_project.json` was saved before any neural
post-2010 scores were inspected. All six cases share pinned inputs and sample
rules. Calibration uses pre-2010 observations; no out-of-sample errors select
hyperparameters, architecture, stopping length or seed.

| Horizon | Monthly origins per credit mode | Matched rows per model | Last origin | Best neural ratio with credit |
| --- | ---: | ---: | --- | ---: |
| 1 month | 199 | 7,715 | 2026-07 | 1.018, embedding |
| 3 months | 197 | 7,633 | 2026-05 | 1.024, shared |
| 12 months | 188 | 7,260 | 2025-08 | 1.036, shared |

The ratio averages each currency's model/RW RMSE equally; 1.000 is the no-change
benchmark. The random walk leads all six full-panel horizon/credit comparisons.
None of the three neural architectures improves the mean ratio in the 54
architecture/horizon/credit/reporting-group cells. Small EMDE baseline advantages
are retained rather than generalized to the full panel or to neural models.

Completed stages:

1. Audit the 39-currency panel, peg intervals, original features and lag rules.
2. Implement small shared, embedding and independent networks with tested
   analytical gradients; pre-2010 early stopping and fixed OOS epochs.
3. Fit monthly random walk, direct AR, Taylor proxy, elastic net and mean controls
   plus all three neural seeds and their arithmetic-mean ensembles.
4. Verify exact scoring keys and original targets across all models/seeds and
   credit modes; verify maturity, calibration timing and control invariance.
5. Export subgroup, per-currency, annual/period, direction, seed and credit
   results; add calendar-aware CW statistics and paired calendar-block intervals.
6. Independently review the completed cases, hashes and statistical scope.
7. Build the 18-page report and Markdown companion. Render all pages and inspect
   their layout, with full-scale checks on architecture, scores, inference and references.

51 relevant tests pass. There are 1,168 monthly origin/case fits and 768,672 saved
prediction rows including seed replicas. The six cases are checkpointed and a
completed-case retry was verified to reuse results with zero refits. The neural
implementation uses NumPy rather than requiring a GPU framework.

Important qualifications: direct horizon AR is not an iterated monthly AR;
the Taylor-style model is a reduced-form proxy without an observed output gap.
The original currency-mean control remains separate. The data are revised
histories; the evaluation is pseudo out of sample and prior work has inspected
these periods. Nominal OLS CW references are distinguished from descriptive
penalized/neural adjusted statistics. No carry-profit result is inferred.

The user-edited working state was backed up at
`/private/tmp/fx-neural-start-20261201-fw98y94_`. Of the 84 previously modified or
untracked files, 82 remain byte-identical; README and the checklist were updated.
Four previously clean placeholder modules were implemented as requested. The
user's notebooks and older report sources remain unchanged. No commit, push,
merge, new predictor download or original-environment modification was performed.

## Visual report revision

The report was subsequently revised to 16 pages: six visual results pages and
ten clearly marked appendix pages. Direct percentage labels replace ratio-heavy
headlines. A 39-currency tile chart explains why the shared three-month network's
favorable pooled error does not describe most currencies; the credit comparison
shows paired intervals and a concrete before/after example. A second visual pass
separates nearby chart labels and simplifies the conclusions. The frozen fits,
forecast rows, analysis outputs and 51-test validation record are unchanged.

[16-page study](neural_project_2026-12-01.md) |
[Reproduction](neural_project_reproduction.md) |
[Independent review](neural_project_review_2026-12-01.md)
