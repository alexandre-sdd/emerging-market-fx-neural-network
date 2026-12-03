# Feature iteration audit

30 November 2026. Read-only comparison of existing workstreams; no downloads,
models or experiments were run.

| Workstream | Definition, timing and overlap |
| --- | --- |
| Original 10 | Seven local baseline inputs (FX changes 1/3/12 months, volatility, REER gap, policy/inflation differentials) plus shared USD NEER and credit. v2 preserves baseline roster and masks. See [dataset guide](forecast_dataset.md), `config/forecast_dataset_v2.json`. |
| Teammate 35 | Recovered notebook defines 20 shared + 15 currency recipes: trade, uncertainty, equity, rates/commodities and BIS-derived features. `rate_diff` closely overlaps policy differential; `own_fx_lag1` overlaps one-month FX history; `cpi_ewm2` / `infl_diff_ewm2` overlap inflation inputs with different smoothing; EUR/CHF move features are related ingredients for correlations, not equivalent predictors. `policy` is current-month domestic rate, unlike lagged baseline. Other exact numeric overlaps are unverified. No saved matrix or RFE outputs. |
| Expanded 43 | v2 has 39 local + 4 shared types, including domestic NEER, three 9-month correlations (EUR/CNY/peers), six train-fitted high/low flags, policy changes and announcements. Flags duplicate continuous correlations; 43 types are not independent signals. Feature definitions: policy audit and config. |
| Policy | 42 selected public records across 16 currencies; two separate IRR histories. Features enter at later of public availability/effect; confirmations are not backdated; announced terminations apply on effective date. Ledger is incomplete; IRR remains retrospective/descriptive and excluded from model features. See [policy audit](currency_policy_audit.md), `config/currency_policy_events.json`. |
| Correlations | Raw FX rolling correlations use nine months. The v2 dataset export uses Dec 2019 peer groups/thresholds; chronological experiments refit them separately at the four 2013/2016/2019/2022 cutoffs (minimum 36 months for flags). Origin-month FX inputs require a month-end research convention; fixed export groups cannot support earlier-origin claims. |

### Existing-data improvements

1. Generate an alias/overlap map from feature dictionaries, separating identical
   inputs from related transformations.
2. For any 35-feature reuse, preserve monthly inputs/masks, resolve provider
   fallbacks and origin availability. The notebook uses full-span coverage,
   preprocessing outside RFECV inner folds, clipped held-out targets, and fixed
   lists/memberships across overlapping windows. See [RFE review](nicole_rfe_review_2026-11-17.md)
   and [source audit](feature_study_source_audit.md).
3. Fix forecast origin convention: contemporaneous FX/correlations may require
   month-end origins or a lag. Existing NEER has a one-month reference lag;
   announcement fields follow public/effect timing.

Material limit: the 35-study numeric matrix and selections are unrecovered, so
numeric redundancy or incremental performance cannot be established. Added
features are candidates, not evidence of forecasting gains.

The [numeric coverage export](../reports/assets/clustering_iteration_feature_coverage.csv)
contains all 43 exact definitions, units, availability rules and sources, plus
observed-row fractions and observed-currency counts in every initial fit, refit
and evaluation block (387 feature-stage records). It uses the prior snapshots;
the unarchived 35-column matrix cannot be assigned numerical coverage here.
