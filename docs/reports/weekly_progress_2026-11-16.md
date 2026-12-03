# Currency structure, economic context and FX forecasting

*Group COST 2 | Week of 16–22 November 2026 | Working draft, updated 17 November*

We have built a reproducible dataset linking currency relationships to available
economic information. A CHF/EUR case study shows how an announced policy can
explain co-movement, while also showing why correlation alone cannot identify a
regime. The first matched forecasting screen finds **no consistent improvement
from the added correlation and policy features**. The next task is to test the
feature blocks with preprocessing and clustering refitted inside chronological
evaluation folds before increasing model complexity.

**17 November execution follow-up:** the [two-page results](two_page_results_2026-11-17.md)
now report the completed chronological Ridge/RFE comparison adapted from Nicole's
upload. Across 4,172 matched evaluation cells per model, cluster RFE gives RMSE
4.759 versus 4.815 for original-input Ridge, but the training-mean control gives
4.707. Its paired improvement interval includes zero; no fitted candidate passes
the development gate. Fixed-model noise checks are complete; 142 tests pass.
The sections below retain the earlier screen and its historical results.

## 1. Progress since the previous update

The earlier report established fixed currency-group candidates and documented
their limited separation. This week's work addresses the feedback to explain
changing relationships, add observable economic context, and make the forecasting
comparison reproducible.

| Workstream | Progress as of 17 November |
| --- | --- |
| Monthly relationships | Computed trailing correlations on raw and median-adjusted returns; nine months primary, with 6/12/18-month alternatives and a 60-month reference |
| Economic explanations | Completed the CHF/EUR case study and expanded the public ledger to 42 selected records across 16 currencies; audited the full sample and excluded USD links |
| Available features | Preserved the 30-predictor v1 export; added a 43-predictor policy-enriched v2 with separate retrospective regime/anchor histories |
| Forecast evidence | Ran an initial matched pooled Ridge screen using the existing inputs, correlations, policy changes and their combination |
| Evaluation design | Specified nested chronological folds and tests for future-data invariance; the new fold runner remains to be implemented |
| Remaining evidence | Noise tests, disclosure-delay sensitivities, broader event coverage, quantitative literature comparison and joint neural forecasting remain pending |

The research question is whether economically interpretable information improves
future FX forecasts beyond existing FX and macro history. Historical explanations
help formulate features; forecasting comparisons determine whether those features
add predictive value. A descriptive association does not establish a causal effect.

## 2. Economic interpretation: CHF and EUR

The dataset quotes local currency units per USD. The ratio of CHF/USD to EUR/USD
is CHF per EUR. If an arrangement constrains that cross rate, the two currencies
can move closely together against USD.

The Swiss National Bank introduced a **CHF 1.20 per EUR minimum** on 6 September
2011. This was a one-sided floor, allowing the cross rate to move above 1.20.
For nine-month windows ending June 2012–December 2014, raw return correlation
averages **0.945**. The starting endpoint ensures that all nine return months
follow the introduction month. The policy is a plausible explanation for the
strong relationship. [Contemporary SNB statement](https://www.snb.ch/en/publications/communication/speeches/2011/ref_20110906_pmh),
[ECB confirmation](https://www.ecb.europa.eu/press/pr/date/2011/html/pr110906.de.html).

The floor was discontinued on 15 January 2015. Nine-month raw correlation drops
from **0.983 in December 2014 to −0.335 in January 2015**. It remains affected
by January's large, opposite-signed monthly CHF/USD and EUR/USD moves until that
observation exits the window: correlation changes from **−0.065 in September
2015 to 0.862 in October**. The timing of the rebound therefore reflects window
composition as well as the underlying currency relationship.
[SNB termination announcement](https://www.snb.ch/en/publications/communication/press-releases/2015/pre_20150115).

![CHF/EUR month-end cross rate and trailing nine-month return correlations, 2010–2022.](assets/weekly_progress_2026-11-16_chf_eur.png)

*Figure 1. Shading marks the announced floor period. The top panel shows monthly
CHF per EUR; the bottom panel shows correlations between the two currencies'
monthly USD returns. Both return views retain January 2015. Median adjustment
subtracts each month's cross-currency median; it is a statistical reference,
not an identified USD shock. Source: saved BIS case-study outputs.*

There is also a useful counterexample: in **2021**, mean nine-month raw correlation
is **0.926**, several years after the floor ended. High correlation does not
require that floor. The SNB's December 2021 assessment describes its policy rate
and willingness to intervene as necessary; this does not identify an intervention
in any particular month. [SNB December 2021 assessment](https://www.snb.ch/public/asset/en/www-snb-ch/publications/communication/press-releases/2021/pre_20211216/publications0_en/pre_20211216.en.pdf).

These are selected historical episodes and overlapping correlation estimates,
not independent causal tests. Their feature-design implication is to keep the
**dated announcement** separate from the **trailing observed relationship**.
The [case study](../clustering_chf_eur_case_study.md) provides the monthly evidence,
alternative return view and window-exit diagnostics.

## 3. A common dataset for the forecasting experiments

The original BIS inputs comprise FX rates, nominal and real effective exchange
rates, policy rates, CPI and quarterly USD credit. The new `context-v1` export
covers **39 currencies, January 1994–August 2026**, on a complete grid of
**15,288 currency-month rows**. Missing observations remain explicit; a grid row
is not necessarily a usable training example.

| Predictor block | Per currency | Shared across currencies |
| --- | ---: | ---: |
| Existing BIS-based baseline | 7 | 3 |
| Lagged domestic NEER change | 1 | 0 |
| Continuous EUR, CNY and peer correlations | 3 | 0 |
| Observed policy-rate changes/divergence | 2 | 1 |
| Training-fitted low/high correlation flags | 6 | 0 |
| Selected public-announcement assertions and recency | 7 | 0 |
| **Total predictor types** | **26** | **4** |

The baseline contains trailing 1/3/12-month FX changes, twelve-month volatility,
the REER gap, domestic–US policy and inflation differentials, USD NEER change,
and the level/growth of outside-US dollar credit. It is separate from the
teammate's ten-feature selection from the 35-candidate study.

The export includes unscaled tables, a feature dictionary, source/reference
information, availability and carry masks, source/output hashes, and twelve-month
sequences with fixed currency channels and 1/3/12-month FX targets. Added optional
features preserve the baseline's eligible sample. Targets that extend beyond a
split cutoff remain unavailable. Policy and USD NEER use one-month reference
lags, CPI/REER two months, and credit two quarters; these are availability
assumptions applied to revised history.

Coverage varies substantially. Across training currency-month cells, EUR
correlation is available for **73.9%**, CNY correlation for **36.9%**, and peer
correlation for **93.0%**. Self-correlations are excluded. Peers use fixed
training-fitted groups, exclude the currency itself and require two available
members. Source gaps, currency launches and the existing peg exclusions matter
for coverage.

The announcement block covers only CNY, DKK, MYR and CHF. Its fields mean **last
documented public assertion**, rather than a complete current regime classification.
They enter only after public availability and, for states, effect. Later floor
termination is not attached to the introduction in advance. Unknown countries
and fields remain missing; carried assertions can be stale. The source-level
export separately retains observed peg periods on the same currency roster.

Shared global variables can help forecasts but have the same value across
currencies at a date. They cannot separate currencies in a same-month
cross-sectional feature clustering without country-specific information or
exposures. See the [dataset guide](../data/forecast_dataset.md) and
[dated source ledger](../clustering_event_ledger.md).

### Policy follow-up: v2

A subsequent audit checks all 39 forecasting currencies plus AED, HKD and SAR.
The new `context-v2-policies` bundle has 43 predictor types, incorporating a
broader dated policy block while preserving the v1 outputs and baseline target
sample. New records include the Czech EUR floor, Morocco's bands and basket
weights, Singapore's effective-rate band, and dated board/float/crawl assertions.

Two pinned IRR releases add historical regime/anchor coverage through 2019 and
2025 respectively. They cover 40 of the 42 audited currencies; Taiwan has a dated
CBC statement instead of an invented IRR code, and the euro area is not assigned
another country's national regime. The historical labels remain descriptive
tables and are excluded from forecasting inputs. These additions have not yet
been tested for predictive value. The [full audit](../data/currency_policy_audit.md)
records the before/after position for every currency and the timing limitations.

## 4. First forecasting results: no consistent gain

The completed prototype predicts three-month FX changes using pooled
currency-month Ridge regressions. Training ends in December 2019, validation in
December 2022, and the test period starts in January 2023. The table reports the
primary **nine-month raw-return correlation** specification. All models score
the same 1,287 validation and 1,598 test target cells across 39 currencies.

| Inputs/control | Validation RMSE | Test RMSE | Validation MAE | Test MAE |
| --- | ---: | ---: | ---: | ---: |
| A: existing baseline | 5.076 | 4.697 | 3.925 | 3.563 |
| B: A + correlations | 5.106 | 4.668 | 3.969 | 3.526 |
| C: A + policy changes | 5.075 | 4.708 | 3.929 | 3.572 |
| D: A + correlations + policy changes | 5.095 | 4.674 | 3.962 | 3.533 |
| Own-FX Ridge | 5.174 | 4.584 | 4.037 | 3.412 |
| Zero-change forecast | 5.280 | 4.587 | 4.157 | 3.446 |
| Currency training-mean forecast | 5.153 | 4.515 | 4.025 | 3.345 |

*Errors are averages of per-currency RMSE/MAE, in percent log FX units; lower is
better. Positive target values mean local depreciation. The Ridge models include
currency indicators and availability information; A–D also retain baseline carry
flags. Regularization is chosen on validation only. Models remain frozen at the
2019 cutoff, with mature training targets. Source: saved primary forecast table.*

Correlations modestly lower test RMSE relative to A, while worsening validation.
Both B and D trail zero-change on the primary test comparison. Policy changes
alone have almost unchanged validation error and slightly worse test error.
The training-mean control has the lowest test error in this primary table.

The window sensitivities are material:

| Raw correlation window | B validation RMSE | B test RMSE |
| --- | ---: | ---: |
| 6 months | 5.095 | 4.681 |
| **9 months, primary** | **5.106** | **4.668** |
| 12 months | 5.126 | 4.639 |
| 18 months | 5.132 | 4.526 |

At eighteen months B beats zero-change on test, while worsening validation
relative to A. Selecting that window after inspecting test results would give
an optimistic impression. Across the reported raw and median-adjusted grids,
none of the B–D settings improves on A in both validation and test RMSE.

This prototype uses current monthly rows, including **8,290 training cells over
219 origin months**. It does not use the twelve-month joint neural sequences.
The new domestic NEER, high/low flags and announcement assertions have not been
evaluated in this screen. **No forecasting result has yet been produced from
the complete expanded dataset.** The [saved findings](../../reports/clustering/context/findings.md)
contain the complete window/view grid and model-selection records.

## 5. Overfitting, leakage and evidence limits

The all-currency sequence loader has far fewer training dates than the flat
panel suggests:

| Forecast horizon | Training origins | Validation origins | Test origins |
| --- | ---: | ---: | ---: |
| 1 month | 90 | 35 | 43 |
| **3 months, primary** | **88** | **33** | **41** |
| 12 months | 79 | 24 | 32 |

*Counts use twelve-month input histories, complete mandatory inputs and at least
one observed target. Optional added inputs leave baseline counts unchanged.*

The 43 predictor types in v2, repeated across currencies and lags, can support
too much model capacity for these samples. Currencies share shocks and neighboring windows
overlap. Correlation flags repeat information in continuous correlations, while
sparse announcement fields may memorize a few countries or episodes.

The implementation fits transformations and thresholds using training data,
uses trailing returns, enforces announcement dates and requires mature targets.
The latest completed full test run reports **137 passed**, including future-data
invariance, missingness, fixed channels, target maturity and monthly/neural label
agreement. Build checks also verify identical baseline/context eligibility.
These checks support implementation correctness; they do not establish forecast
accuracy or rule out all sources of hindsight.

Three limits remain central. First, BIS history is revised and assumed lags do
not recreate release vintages. Second, peg exclusions and the selected episodes
include retrospective research choices. Third, evaluation periods have already
been inspected. Results therefore remain exploratory. A cluster or threshold
fitted through 2019 also cannot be reused for a claimed 2010 forecast; every
historical fold needs its own fitted objects.

## 6. Feature-study recovery and remaining work

Nicole's 17 November commit **`1fc382b`** resolves the missing generating
notebook for the **35-candidate RFE/RFECV study**. We identified all 35 recipes
and provider requests: **20 shared and 15 currency-specific**. The earlier PDF
named only its top twenty. The source contains pooled RFE/RFECV and a comparison
of pooled Ridge with one Ridge per fixed currency group. Cluster-specific RFE
and noise tests are Nicole's proposed follow-up, rather than completed results
in the uploaded code. All three RFE cells have no saved outputs, and the numerical
input snapshots remain unrecovered.

Source review confirmed that full-history feature coverage can change earlier
prepared inputs and eligibility. RFECV also receives preprocessing fitted on its
entire outer training window, including its inner held-out periods. Fixed lists
and cluster memberships need dated provenance; held-out targets are currently
clipped. These choices need correction or separate reporting before treating the
study as forecast evidence. We did not run live downloads or retrain the notebook.
The study's R² benchmark and transformed targets differ from the MAE/RMSE screen
above. [Source audit](../data/feature_study_source_audit.md),
[review and team handoff](../data/nicole_rfe_review_2026-11-17.md).

The existing R2K implementation remains a reference for evolving return and
volatility states. Comparing the economic interpretation with anchor/regime
benchmarks is still pending; identifying relevant papers is not a completed
quantitative replication. Complete origin-time announcement histories, intervention disclosures,
IMF/debt events and US political variables also remain to be sourced and dated.

Coordinate Nicole's cluster RFE/noise work with Alexandre's policy dataset and
validation work, using the same target units, matched origins and chronological
folds. The immediate experimental sequence is:

1. Implement matched A–E Ridge comparisons: baseline; + correlations; + policy
   changes; + both; + lagged domestic NEER. Keep flags and selected announcements
   as separate later experiments.
2. Implement the specified chronological folds, with penalty tuning on past
   blocks and complete refitting of clustering, preprocessing and thresholds
   before each evaluation block. Verify that later observations and outcomes
   cannot change earlier fitted objects or predictions.
3. Export per-currency and equal-currency errors, matched scored indices and
   fitted metadata; run 5%/10% noise, window and disclosure-delay checks. Use
   synchronized time-block uncertainty rather than independent-row resampling.
4. Test compact pooled versus fixed-group neural models only if development
   results justify the extra complexity, matching inputs, origins, targets and
   parameter budgets. Fresh unseen observations after a recorded specification
   freeze are needed for a prospective test.

The fold runner, first expanded-dataset model scores and fixed-model noise
results are now in the linked two-page follow-up. Training-noise selection refits,
new window/delay sensitivities and neural-model comparisons remain pending. The [execution specification](../data/forecast_validation_plan.md)
records the proposed dates, penalty grid and selection rules; the
[shared checklist](../clustering_todo.md) tracks completion.

## Reproduction and evidence

From the repository root, with the local BIS snapshot and project dependencies:

```bash
.venv/bin/python scripts/run_currency_context.py
.venv/bin/python scripts/analyze_chf_eur_episode.py
.venv/bin/python scripts/build_forecast_dataset.py --archive
.venv/bin/python scripts/build_weekly_report_figures.py
```

For the policy follow-up, with the pinned IRR source files downloaded:

```bash
.venv/bin/python scripts/download_regime_data.py
.venv/bin/python scripts/build_currency_policy_dataset.py --archive
```

The [currency-by-currency audit](../data/currency_policy_audit.md) links the v2
CSV and ZIP. All 37 v2 output hashes, source/implementation hashes and archived
bytes were verified. Targets, baseline input arrays and sample eligibility match
v1. The figure evidence snapshot below covers the original v1 screen; v2 has
its own build manifest and no new forecast-performance result.


The dataset and forecast tables remain local generated outputs. This report,
its figure and its [evidence snapshot](assets/weekly_progress_2026-11-16_evidence.json)
are stored together. The snapshot records the reported tables and input/figure
hashes; the original manifests retain source and implementation provenance.
