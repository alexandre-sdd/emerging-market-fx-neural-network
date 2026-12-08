# Nicole's RFE upload: review and team handoff

17 November 2026. Reviewed Nicole's immutable commit
[`1fc382b`](https://github.com/alexandre-sdd/emerging-market-fx-neural-network/commit/1fc382ba917352dfaf2aad8f4c0aa524bf896b7a),
authored at 16:20 UTC. The actual path is
[`notebooks/fx_cleaned.ipynb`](https://github.com/alexandre-sdd/emerging-market-fx-neural-network/blob/1fc382ba917352dfaf2aad8f4c0aa524bf896b7a/notebooks/fx_cleaned.ipynb).
The working branch and notebook edits were preserved; this review used a separate
snapshot fetched through the GitHub connector, without merging or executing it.

**Outcome:** the missing generating code and all 35 candidate names are recovered.
The upload supplies pooled RFE/RFECV and a fixed-list cluster Ridge comparison.
Cluster-specific RFE and noise experiments remain Nicole's proposed follow-up.
Several timing and evaluation choices need correction or explicit treatment
before interpreting the results as forecasting evidence.

## What is in the notebook

Cell numbers below are zero-based, matching the notebook JSON.

| Cells | Implemented work |
| --- | --- |
| 5–7 | BIS feature transformations; live Yahoo/FRED/GPR downloads; trade, uncertainty, market and domestic differential recipes |
| 31 | 35 candidate names; random-forest RFE selecting 10; RFECV with a minimum of 10; pooled Ridge and two MLP sizes across eight rolling calendar windows |
| 32 | Ridge using fixed 10/19 lists, plus per-window RFE selecting those fixed counts; the 19-feature per-window mode is RFE, not a fresh RFECV count search |
| 33 | One pooled Ridge versus one Ridge per each of three fixed currency groups, using the same fixed 10/19 lists |

The full candidate set has **20 shared and 15 currency-specific recipes**. The
ten-feature fixed list is entirely shared; the nineteen-feature list has eighteen
shared series and the domestic–US policy differential. Cluster models can learn
different responses to those shared predictors, but the predictors alone do not
identify different currencies in same-date cross-sectional clustering.

The [inventory](../../config/feature_study_inventory.json) now records all 35
names, recipes, provider/ticker requests and source cells. It preserves the PDF's
twenty ranked descriptions separately. These are the notebook's requested
definitions, not verified saved numerical series. Failed downloads can reduce
the runtime candidate set, and FRED fallback choices can change the actual source.

All three RFE cells have **no saved outputs** in this commit. A saved feature
matrix and per-window selection/model exports are therefore still needed to
reproduce or reconcile the PDF results. No new model scores are claimed here.

## Findings to address before the next experiment

1. **Feature availability uses future coverage.** In cell 31, `full_inputs2`
   chooses a currency's available features from `M[base]`, where `base` spans all
   target-valid months from 2000 onward. It runs before each window is split.
   Future availability can therefore alter earlier columns and eligible rows.
   An isolated execution of that function confirmed this: changing only the
   last five of ten observations changed the prepared first five inputs and
   their eligibility. Compute coverage on each fit's past data, then apply the
   frozen rule forward with explicit missingness masks.

2. **RFECV preprocessing is fitted outside its internal folds.** Cell 31 fits
   per-currency percentile bounds, scalers, and target clipping/scales on the
   entire outer training window before passing arrays to RFECV. That window
   includes RFECV's held-out inner blocks. In particular, target bounds/scales
   and nonlinear input clipping can use information unavailable at an inner
   fit date. Refit those objects inside every inner fold. Scaling alone is
   largely irrelevant to forest splits; that does not remove the target and
   clipping issue. The official guidance is to learn preprocessing only from
   the applicable training subset, using a suitable pipeline or an explicit
   fold loop. See [scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

3. **The fixed lists and memberships need dated provenance.** Cells 32–33 reuse
   hard-coded lists summarized across overlapping windows. A later window's
   training years overlap earlier evaluation years. Those fixed-list comparisons
   are retrospective. Cell 33 also supplies memberships without their fit dates.
   Record the clustering source/cutoff and refit it on each fold's past data;
   a grouping fitted through 2019 cannot support a forecast fit ending in 2015.
   Do not transfer our frozen 2011–2019 grouping to earlier folds unchanged.

4. **Evaluation targets are clipped.** `ys` applies training-estimated percentile
   bounds to validation and test outcomes too. This defines a clipped-target
   score rather than forecast error on actual returns, suppressing the impact
   of large moves. Keep training clipping as a separately declared modeling
   choice; retain original held-out outcomes and report RMSE/MAE in original
   units plus explicit zero-change and training-mean benchmarks. Nicole's R²
   is relative to each currency's training mean, not the usual test-mean R².

5. **Use calendar splits and stable scored rows.** The RFECV gap is specified as
   `3 * number_of_currencies` rows; missing observations make its calendar
   interpretation variable. This is not proof of horizon leakage by itself.
   Split whole origin months and check actual target endpoints. The outer test
   origin mask also runs to each window's last month while its targets can
   extend beyond that nominal year. Define whether window endpoints constrain
   origins or realized labels. Rows currently require every coverage-retained
   candidate even when the final model uses only a subset; export matched scored
   indices so missingness cannot explain apparent feature or cluster gains.
   [TimeSeriesSplit's `gap` counts samples](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

These are findings from source inspection plus the isolated coverage probe,
not a complete numerical reproduction. Live revised Yahoo/FRED/BIS histories
also do not recreate what was published at each historical forecast origin.

## Suggested division of work

| Owner, subject to team agreement | Next concrete deliverable |
| --- | --- |
| Nicole | Cluster-specific RFE on the common chronological folds; export selected names, counts, per-currency scores, origins and seeds |
| Alexandre | Share policy dataset v2 and the currency audit; align the timing/missingness contract and clustering fit dates with Nicole |
| Shared review | Agree on target units, fold dates and benchmarks; discuss validation choices with Will before treating scores as evidence |

Keep the 35-feature study and the 43-type policy dataset as distinct versions
until definitions and numerical overlaps are reconciled. Do not concatenate
them and count repeated economic measures as new information.

For the noise experiment, distinguish three questions:

- **Prediction sensitivity:** perturb continuous held-out inputs by 5%/10% of
  training-estimated feature scale, with the clean-fitted pipeline frozen.
- **Selection stability:** perturb training inputs and rerun preprocessing,
  selection and model fitting, scoring on matched clean evaluation observations.
- **Membership stability:** perturb the returns used to fit clusters and rerun
  clustering; compare memberships with a label-invariant measure. This is a
  separate experiment from perturbing forecast predictors.

Use ten recorded seeds and report selection frequencies, set overlap, score
variation and the clean baseline. Preserve missingness masks, policy flags and
dates. A shared raw series must receive the same perturbation across currencies
at a date, rather than creating artificial country-specific observations.
Specify whether noise is applied to source series or derived features; those
are different experiments. Results need not improve or remain identical to be
informative. RFE stability alone does not establish forecasting skill or valid
currency clusters.

## Evidence and reproducibility

The ignored local snapshot is
`reports/clustering/context/research_sources/nicole_fx_cleaned_1fc382b.ipynb`.
Its Git blob SHA-1 matches `dc00a48e165b7f71062dc17de4f3394c103631b7`;
SHA-256 is `49da1de3b684ce804b4ae09968a6fe95c1359f5107adc6f16d3c198d3dab0c24`.
An adjacent source-only export and `nicole_1fc382b_review_evidence.json` record
the inspected cells and isolated coverage probe. The immutable GitHub link
above remains accessible when sharing this Markdown without local artifacts.

No live input downloads, full notebook run, model training, noise study, or
merge was performed during this review. The dataset's existing 137 passing
tests concern our pipeline; they do not validate Nicole's notebook.
