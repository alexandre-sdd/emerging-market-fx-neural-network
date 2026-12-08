# Economic context for currency clusters

17 November 2026 | Group COST 2 | Visual two-page update

**Main contribution:** a broader, traceable policy dataset and concrete explanations of changing currency relationships. Forecast gains remain uncertain.

| Audited currencies | Selected public records | Predictor types | Pipeline tests |
| --- | --- | --- | --- |
| 39 forecasting + 3 descriptive | 10 to 42, across 16 currencies | 30 to 43; 13 added policy fields | 142 passed |

## 1. Policy data and clustering interpretation

The audit identifies missing floors, pegs, boards, bands, baskets and crawl/float assertions while preserving the 39-currency forecasting roster. AED, HKD and SAR remain descriptive extensions.

![Policy coverage: existing and newly encoded families](assets/two_page_results_2026-11-17_policy_coverage.png)

Examples summarize positive assertions across the selected event history, not current regimes. Empty cells do not establish that a policy never existed. The 42-record ledger is incomplete.

![CHF/EUR trailing correlations with floor and exit dates](assets/two_page_results_2026-11-17_chf_eur.png)

**CHF/EUR evidence:** mean raw nine-month correlation is **0.945** during fully post-introduction floor windows (Jun 2012-Dec 2014, n=31), **-0.111** for windows containing January 2015 (n=9), and **0.926** in 2021 without the floor (n=12). High correlation alone cannot identify a peg. These retrospectively selected comparisons are descriptive, not causal tests.

**Used to make forecasts:** add a policy after it is announced and begins. For example, the CHF floor enters in September 2011. Its removal appears only from January 2015.

**Used to explain past clusters:** later studies label past periods as a peg or a float. These labels help explain clusters. They stay out of forecasts so the model cannot use future information.

Dataset: January 1994-August 2026, 15,288 forecasting currency-month rows, 39 local plus four shared predictor types, and the original fixed neural currency axis.

---

## 2. Do the new inputs improve forecasts?

**Not reliably yet.** Adding inputs and currency groups produces only small gains. A simple forecast based on each currency's past average still performs best.

### Compare four ways to make the same forecast

We predict currency changes three months ahead. All methods use the same 39 currencies and 4,172 observed targets, across testing periods in 2017-19, 2020-22 and 2023-26.

![Four forecasting approaches: errors are close and the historical-average benchmark leads](assets/two_page_results_2026-11-17_forecast_rmse.png)

The error score is the mean per-currency RMSE in percent log-change units; lower is better. The simple historical-average forecast uses each currency's own average three-month change from its training data. The bars start at zero to show the size of the differences.

The grouped ten-input model reduces error from **4.815** to **4.759**, a **1.2%** improvement over the original model. The expanded 43-input model scores **4.783**. The simple average forecast is better at **4.707**.

The grouped model's improvement is uncertain: its error difference versus the original model is **-0.057**, with a conditional 95% interval of **[-0.107, +0.037]**. Because this range includes zero, the observed reduction is not convincing evidence of a gain. The calculation uses 500 paired six-month block draws; it does not adjust for choosing among models or features.

### What did selecting the inputs tell us?

Recursive feature elimination (RFE) keeps ten of the 43 inputs before each test period. For grouped forecasts, selection and fitting are performed separately for each of three currency groups.

- **Link to the Chinese yuan kept:** the pooled ten-input model retained the measure of how closely currencies move with the Chinese yuan (CNY) in all three rounds, alongside six existing FX/macroeconomic inputs: annual FX change, policy-rate differential, USD credit stock/growth, USD NEER change and FX volatility.
- **Policy events not chosen:** no dated policy-announcement field entered a pooled or cluster RFE refit subset. Limited coverage may be one reason. This does not reject their economic role, but their forecasting value remains unproven.

**Noise check:** small random changes to numeric inputs at 10% of their training variation raised mean error by less than 0.1% in each of the original-input, all-43 and pooled-RFE models over ten seeds. The models stayed fixed. This does not tell us whether input choices or currency groups survive retraining; flags, targets, masks and dates were preserved.

### Next step

Fill gaps in dated policy records, vary publication delays and test windows, and repeat selection with noisy training data before increasing model complexity.

**Study connection:** this applies the earlier feature-selection approach to the available 43-input policy panel. The earlier study's fixed ten inputs are shared global series; the added policy/correlation descriptors vary across currencies. Its original 35-feature numerical snapshot remains unavailable, so its earlier scores are not reproduced here.

**Technical details:** preprocessing, currency groups and selection are fitted on past data at each cutoff. Training targets must already be realized; held-out returns are not clipped. The development choice precedes the final testing period. Revised BIS history, assumed lags, retrospective peg exclusions and prior inspection of these periods limit interpretation. No fitted candidate beat both baseline Ridge and zero change in both development folds. Full-43 comparisons add several feature blocks rather than isolating announcement fields. These are pooled row models, not joint neural forecasts.

Sources and full evidence: [policy audit](../data/currency_policy_audit.md), [CHF/EUR case study](../clustering_chf_eur_case_study.md), [feature-selection code review](../data/nicole_rfe_review_2026-11-17.md), [all 12 model scores](../../reports/forecasting/nicole_adapted_2026-11-17/fold_summary.csv), [manifest](../../reports/forecasting/nicole_adapted_2026-11-17/manifest.json), [detailed uncertainty figure](assets/two_page_results_2026-11-17_uncertainty.svg), [experiment specification](../../config/nicole_adapted_experiment.json). Rebuild: .venv/bin/python scripts/build_two_page_results.py.
