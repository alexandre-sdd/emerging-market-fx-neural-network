# Next experiments: forecast validation

Updated 17 November 2026. **The chronological runner and first adapted RFE/cluster
comparison are now executed.** [Two-page results](../reports/two_page_results_2026-11-17.md)
report 12 models, three folds, 4,172 matched evaluation cells per model, fixed-model
5%/10% input noise over ten seeds, and paired time-block uncertainty. The full
pipeline suite has 142 passing tests.

The original A–E specification below is retained. The execution also compares
all 43 v2 predictors, pooled ten-feature RFE and per-cluster models as an explicit
adaptation of Nicole's uploaded approach. RFE selects within each dated fit;
its feature count and forest settings are fixed, not RFECV-tuned. The original
BIS-only screen remains a separate earlier result.

Overall cluster-RFE RMSE is 4.759 versus 4.815 for baseline Ridge and 4.707 for
the currency training mean. No fitted candidate beats both baseline Ridge and
zero change in both development folds. These results do not pass the stated
gate for greater neural-model complexity. Training-noise selection refits,
new fold-specific window/delay tests and neural models remain pending.

## 1. Freeze the comparison

Use three-month cumulative FX log change as the primary target, nine-month raw
return correlations, the existing 39-currency forecasting sample and original
target units. Keep 1/12-month horizons and other correlation windows as separately
reported sensitivities. Do not use them to choose the primary specification.

| Model | Numeric predictors | Question |
| --- | --- | --- |
| A | Original 10 | Baseline |
| B | A + 3 continuous correlations | Does recent co-movement help? |
| C | A + 3 policy-change predictors | Does observed policy divergence help? |
| D | A + correlations + policy changes | Do the blocks complement each other? |
| E | A + lagged domestic NEER change | Does the unused original BIS measure help? |

Include zero-change and own-FX Ridge controls. Keep currency indicators,
missingness/carry information, regularization candidates and scoring rows
consistent. The six correlation flags and seven sparse announcement fields stay
outside the primary comparison; evaluate them later as separate alternatives or
additions to a development-selected specification.

## 2. Implement chronological folds

Use pooled currency-month Ridge for this first stage. The following calendar
blocks define the proposed nested procedure; labels must mature inside each block.
All currencies move between blocks together.

| Fold | Initial fit through | Penalty tuning period | Refit through | Evaluation period |
| --- | --- | --- | --- | --- |
| 1 | 2013-12 | 2014–2016 | 2016-12 | 2017–2019 |
| 2 | 2016-12 | 2017–2019 | 2019-12 | 2020–2022 |
| 3 | 2019-12 | 2020–2022 | 2022-12 | 2023–2026-08 |

For each initial fit and refit, rebuild groups, thresholds, scaling and imputation
from that fit's past data. Peer clustering starts in 2011 and ends at the relevant
fit cutoff. The runner must validate complete common clustering histories and
sufficient mature model-training observations, then fail visibly if a proposed
fold is infeasible. Do not silently drop currencies or move dates after seeing
scores.

Select the Ridge penalty from `[0.001, 0.01, 0.1, 1.0]` on the tuning period only,
using mean per-currency RMSE. Refit the complete selected procedure through the
refit cutoff and freeze it during that fold's evaluation. Use the same mature
target cells for every competing model; new optional inputs cannot change them.
No random row split is permitted. Future labels, target endpoints, source-level
tables and provenance identifiers are excluded from predictor columns.

Required checks: changing observations after a fit cutoff cannot alter fitted
objects; changing later outcomes cannot alter earlier predictions; every training
target matures by its fit cutoff; every feature obeys its availability rule;
every comparison has identical scored target cells and fixed currency channels.

Folds 1–2 provide development evidence. Freeze the feature decision before the
new fold-3 run. All these historical periods have previously been inspected in
project work; even the new fold-3 results remain exploratory. Fresh unseen
observations after a recorded specification freeze are needed for a prospective
test. Reference lags do not remove revised-vintage or retrospective-sample limits.

## 3. Report results and robustness

Export predictions, per-currency RMSE/MAE, equal-currency aggregates, errors
relative to zero-change, the penalty-selection table, fold-specific fitted
metadata, scored indices and source/configuration/output hashes. Report all
prespecified model/fold results, including unfavorable ones. Show variation over
time and currencies; currency-month rows are not independent replications.

Then apply the existing robustness specification: 5%/10% training-scale noise
over ten seeds, alternate correlation windows, and an extra month of availability
delay. Distinguish fixed-model input perturbations from full pipeline refits.
Do not perturb targets, masks or categories. Draw global input noise once per
month. Event timing tests apply when the separate announcement experiment runs.
Use synchronized time-block uncertainty rather than an independent-row bootstrap.

## 4. Decide whether to proceed to neural models

Proceed only if development results show useful, reasonably consistent gains
relative to both the original-input Ridge and zero-change controls, without being
dominated by one currency or episode. Otherwise retain the simpler baseline and
report that the added block did not help. No positive outcome is required.

If justified, compare a compact shared neural model with fixed-group models on
identical sequence origins, target cells, input blocks and comparable parameter
budgets. Record seed variation and model size. Keep the announcement block's
limited four-currency coverage explicit. A large network using all 30 predictor
types is not the starting experiment.

## 5. Nicole's RFE follow-up

The [17 November notebook review](nicole_rfe_review_2026-11-17.md) recovers all
35 feature recipes. Keep this study distinct from our 43-type v2 dataset until
numerical definitions and overlaps are reconciled. Coordinate cluster-specific
selection and noise tests with Nicole, who is already undertaking that work.

Before a comparable RFE run, select coverage from each fit's past data, refit
clipping/scaling/target transformations within every internal fold, use dated
cluster fits, and export original held-out targets plus exact scored indices.
The uploaded fixed 10/19 lists remain retrospective. RFE's selected features
optimize the forest criterion; assess their value for Ridge/MLPs on separate
chronological development blocks. Report prediction sensitivity, selection
stability and clustering stability as separate noise experiments.
