# Neural exchange-rate forecasts

1 December 2026 · 39 currencies · 1-, 3- and 12-month horizons

## 1. No network reduces average forecast error

_39 currencies · 1-, 3- and 12-month forecasts · Monthly historical evaluation from January 2010_

- **6/6** Full-panel comparisons led by the random walk
- **0/3** Neural designs beating no change in any full-panel comparison

![Lowest-error neural architecture in each historical comparison. Open dots show credit off. Filled dots show credit on.](assets/neural_project_2026-12-01_results_best_networks.png)

Lowest-error neural architecture in each historical comparison. Open dots show credit off. Filled dots show credit on.

> **How to read:** 0% means the same RMSE as the random walk. +5% means 5% higher error, measured by averaging each currency's own error ratio.

No change forecasts the current exchange rate at every horizon. Even the lowest-error network stays above that reference in each case. The chart selects the lowest historical error for display. The underlying forecasts use three preselected seeds, averaged before scoring.

USD credit helped some fits and hurt others. The results on the following pages show where that happened and why lower pooled error in one case did not extend to most currencies.

## 2. Separate networks usually have the highest error

_The individual models finish last among the three neural architectures in 5 of 6 full-panel comparisons._

![At each horizon, open dots show credit off and filled dots show credit on. Zero is the random-walk error.](assets/neural_project_2026-12-01_results_architectures.png)

At each horizon, open dots show credit off and filled dots show credit on. Zero is the random-walk error.

**Shared** learns one rule for all currencies. **Embedding** adds two learned values per currency to a common rule. **Individual** fits a separate rule for each currency.

The embedding has the lowest neural error at one month in both credit modes and at three months without credit. Its twelve-month error with credit is the highest of all the neural configurations. At that horizon with credit, the simpler shared net has the lowest neural error.

> Pooling generally helps this particular compact model family. Architecture selection from these historical rankings would need confirmation on new forecast dates.

## 3. USD credit helps some models and hurts others

_Compare the same currencies and dates after adding the lagged USD credit level and annual growth._

![Left of zero favors including credit. Right of zero favors leaving it out. Dots show the observed change and lines show paired 95% intervals.](assets/neural_project_2026-12-01_results_credit_intervals.png)

Left of zero favors including credit. Right of zero favors leaving it out. Dots show the observed change and lines show paired 95% intervals.

- **-3.6 pp** 12m shared net · interval crosses zero
- **-3.2 pp** 12m individual nets · interval below zero
- **+10.1 pp** 12m embedding net · interval above zero

At twelve months, credit lowers the shared network's extra error from 7.2% to 3.6% above no change. The individual networks also improve; the embedding network gets worse. None reaches the random walk. At one and three months, all displayed intervals cross zero.

Intervals use 300 paired resamples of 12-month calendar blocks and are conditional on the fitted forecasts. The broad dollar index stays in both versions, and each version uses its own pre-2010 calibration.

## 4. No neural model lowers average error in either group

_Best network with credit in each horizon, compared with no change within the same economy group._

![Dots show the lowest historical neural error in each group and horizon. The appendix includes both credit settings and all benchmarks.](assets/neural_project_2026-12-01_results_groups.png)

Dots show the lowest historical neural error in each group and horizon. The appendix includes both credit settings and all benchmarks.

All three networks have higher average currency error than no change in the advanced and emerging/developing groups, with and without credit. The difference at three months is smaller in emerging and developing economies.

> **Small linear exception.** At three months with credit, pooled elastic net reduces average error by only **0.17%** in emerging and developing economies. The paired interval is [-2.40, +2.16] percentage points and crosses zero.

The historical currency mean also has small point-estimate gains in that group at shorter horizons. Group labels are used for reporting. The groups are evaluated using forecasts from the same panel-wide experiment.

## 5. Only 5 of 39 currencies improve

_Three-month shared network with credit. Every tile represents one currency's RMSE against its own random walk._

![Teal tiles have lower RMSE than no change. Orange tiles have equal or higher RMSE.](assets/neural_project_2026-12-01_results_currency_tiles.png)

Teal tiles have lower RMSE than no change. Orange tiles have equal or higher RMSE.

- **+2.4%** Mean relative error · each currency counts equally
- **+2.9%** Median relative error · typical currency

- **-0.7%** Pooled error · all forecast rows
- **+1.7%** Pooled error after omitting the Argentine peso score

These scores use the same forecasts. Pooled errors give more weight to currencies with bigger moves. Here the favorable pooled result depends on Argentina; it does not describe most currencies. The mean relative error gives each currency equal weight.

Argentina stays in the primary results. The omission only recalculates the pooled score from the other forecasts and leaves the fitted models intact.

## 6. Correct direction is not enough

_Twelve-month elastic-net forecasts with credit illustrate the difference between getting the sign and the size right._

- **60.9%** Correct direction among eligible signs
- **+1.8%** Average error vs no change

Elastic net gets the direction right on 4,424 of 7,260 scored signs. The random walk forecasts zero and therefore has no sign score. A high correct-sign rate can coexist with larger forecast errors.

### What the results support

**Keep no change as the full-panel reference.** It has the lowest average currency error at every tested horizon and in both credit settings.

**Treat credit as a model-specific input.** Its most pronounced twelve-month effects run in opposite directions across networks. Neither improved network reaches the random walk.

**Fix the next model before testing new months.** Record its inputs, settings and evaluation rule before those outcomes are known. These results apply to the compact networks, features and historical sample tested here.

> **Confidence in the comparison:** 51 focused checks passed. Tuning uses data ending before 2010 and all models at a horizon see the same evaluation dates. The data are revised BIS histories, so this is a historical simulation.

---

# Technical appendix

## 7. Which currencies and months enter

_The roster and monthly scoring support capture two different aspects of coverage._

The BIS source panel spans 1994-01 through 2026-08. The roster contains 16 advanced and 23 emerging and developing (EMDE) currencies, using pinned April 2026 IMF economy groups. The euro area has a single EUR series.

![Lines show matched currency coverage at each forecast origin. The 12-month series ends earlier because its outcomes take longer to mature.](assets/neural_project_2026-12-01_coverage.png)

Lines show matched currency coverage at each forecast origin. The 12-month series ends earlier because its outcomes take longer to mature.

| Horizon | First | Last | First input-eligible | First scored | Total rows | History exclusions |
| --- | --- | --- | --- | --- | --- | --- |
| 1 month | 2010-01 | 2026-07 | 38 | 38 | 7,715 | 27 |
| 3 months | 2010-01 | 2026-05 | 38 | 38 | 7,633 | 31 |
| 12 months | 2010-01 | 2025-08 | 38 | 37 | 7,260 | 53 |

USD pegs AED, HKD and SAR are excluded throughout. FX history is reset across currency launch, missing FX and excluded months. The pinned USD-peg windows for ARS end January 2002, for MYR end July 2005, and for CNY end July 2006 and June 2010. A target must stay within a contiguous retained FX segment.

**Advanced (16)** AUD, CAD, CHF, CZK, DKK, EUR, GBP, ILS, ISK, JPY, KRW, NOK, NZD, SEK, SGD, TWD.

**EMDE (23)** ARS, BAM, BRL, CLP, CNY, COP, DZD, HUF, IDR, INR, MAD, MKD, MXN, MYR, PEN, PHP, PLN, RON, RSD, RUB, THB, TRY, ZAR.

## 8. The original signals and their timing

_Seven local predictors, three common predictors and four indicators for data availability._

| Economic input | Construction | Most recent reference |
| --- | --- | --- |
| FX momentum (3) | Cumulative log changes over the trailing 1, 3 and 12 months. | Origin month |
| FX volatility (1) | Annualized sample standard deviation of the last 12 monthly log changes. | Origin month |
| REER gap (1) | Real effective exchange rate in logs vs the preceding 60-month log mean, scaled by 100. | Two months earlier |
| Rate and inflation (2) | Domestic-minus-US policy rates and domestic-minus-US YoY log CPI inflation. | One and two months earlier, respectively |
| Broad USD index (1) | Monthly log change in the BIS broad US nominal effective exchange rate. | One month earlier |
| USD credit (2) | Log of the USD credit stock and its 4-quarter log change × 100. | Two quarters earlier |

![Illustrative calendar mapping. Each forecast uses the two-quarter lag of its origin quarter.](assets/neural_project_2026-12-01_credit_timeline.png)

Illustrative calendar mapping. Each forecast uses the two-quarter lag of its origin quarter.

On input-eligible rows starting 2001-07, the policy rate differential is missing on 12.1% and the inflation differential on 5.8%. Each dated fit uses its own pooled training median to fill blanks. Each differential also has a missing-value indicator and a separate flag for a permitted one-month causal carry.

The USD index measures the BIS trade-weighted broad basket. Credit is an aggregate common input from BIS series Q:USD:3P:N:A:I:B:USD. The project calculates annual credit growth from the stock series. [BIS effective exchange rates](https://data.bis.org/topics/EER) · [BIS Global Liquidity Indicators](https://data.bis.org/topics/GLI).

## 9. Only finished outcomes enter training

_The simulated timeline prevents a model from seeing the return it is being asked to predict._

![Illustration for the three-month horizon. Training endpoints can equal the current origin.](assets/neural_project_2026-12-01_target_timeline.png)

Illustration for the three-month horizon. Training endpoints can equal the current origin.

### At each monthly origin

Start with only observations whose future outcomes end by that month. Count mature rows per currency, then retain currencies meeting the 36-row requirement. Fit imputation, predictor scaling and target scaling on the resulting expanding historical window. Refit all coefficients and neural weights on this window and predict the next h months.

### Before the January 2010 evaluation

Calibration starts with training targets ending by December 2007. Validation origins start January 2008 and their outcomes end no later than December 2009. Validation data select the elastic-net penalty and neural epoch counts. Those choices remain fixed through the evaluation.

### Why the matched rows matter

The final score uses the same realized return wherever a model comparison appears. Each credit pair also uses equal training support. At twelve months, a January 2020 forecast can use a January 2019 training origin if its outcome ends January 2020. A February 2019 training origin still has one month left to mature.

### How the starting papers inform the design

The use of regularized FX predictors draws on Filippou, Rapach, Taylor and Zhou (2021). The no-change benchmark and comparisons across horizons, currencies and metrics follow the evaluation approach of Cheung, Chinn, Garcia Pascual and Zhang (2019). The three neural nets adapt these ideas to this project's monthly panel and original predictors. [2021 working paper](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf) · [2019 author copy](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf).

## 10. Benchmarks and neural model specifications

_The benchmarks are estimation alternatives. Every neural architecture uses one eight-unit tanh hidden layer and a linear output._

| Benchmark | Dated fit and forecast | What the comparison measures |
| --- | --- | --- |
| Random walk | No fitted coefficients. Forecast zero cumulative log change at every horizon. | Does a forecast improve on keeping today's level? |
| Direct AR | Currency-level OLS: intercept plus preceding h-month FX change. Fit separately for each h. | Does persistence or reversal in a matching-horizon movement predict the next move? |
| Taylor proxy | Currency-level OLS: intercept, policy and inflation differentials and REER gap. | How far can a small local macro regression go? |
| Elastic net | One pooled penalized linear fit on the same transformed inputs as the shared net. | Does the hidden layer help beyond a regularized common linear specification? |
| Currency mean | Mean of the currency's mature training returns at that horizon. | Does any model improve on historical average drift? |

| Neural design | How weights are shared | Parameters credit off | Parameters credit on |
| --- | --- | --- | --- |
| Shared | One MLP without currency ID | 113 | 129 |
| Embedding | One MLP plus two learned values per currency | 207 | 223 |
| Individual | Separate weights; common dated preprocessing | 4,407 | 5,031 |

Direct AR uses the trailing h-month change, so the 3- and 12-month forecasts are estimated directly. The Taylor proxy uses rates, inflation and the REER gap. Output or unemployment gaps can enter Taylor-rule forecasting models and are outside the available input set. [Molodtsova and Papell (2012)](https://www.nber.org/system/files/working_papers/w18330/w18330.pdf).

Shared and embedding fits weight currencies equally in training. Individual nets minimize their own mean loss. Parameter counts cover 39 currencies per seed. Elastic net and the shared network use the same 12 or 14 transformed inputs, including four data-quality flags.

## 11. Training budgets chosen before evaluation

_Validation chooses how long to train and which elastic-net penalty to use._

![Illustrated at three months with credit using seed 0. Dots mark each run's best epoch on the pre-2010 validation window.](assets/neural_project_2026-12-01_calibration.png)

Illustrated at three months with credit using seed 0. Dots mark each run's best epoch on the pre-2010 validation window.

| Horizon / credit | Currencies | Train rows | Val. rows | Shared epochs | Embed. epochs | Indiv. epochs | EN alpha / mix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1m off | 37 | 2,772 | 851 | 12 | 10 | 13 | 0.01 / 0.75 |
| 1m on | 37 | 2,772 | 851 | 19 | 24 | 15 | 0.1 / 0.75 |
| 3m off | 37 | 2,698 | 777 | 11 | 8 | 9 | 0.1 / 0.75 |
| 3m on | 37 | 2,698 | 777 | 13 | 26 | 9 | 0.1 / 0.75 |
| 12m off | 36 | 2,331 | 432 | 9 | 6 | 1 | 0.1 / 0.75 |
| 12m on | 36 | 2,331 | 432 | 15 | 4 | 8 | 0.1 / 0.25 |

Each architecture's epoch budget is the median of its three best validation epochs. Patience is 10 epochs and the calibration limit is 80. The plot shows equal-currency weighted validation MSE in standardized target units. Elastic net chooses the smallest mean currency validation RMSE among six penalties.

Dated neural fits use deterministic full-batch Adam with learning rate 0.01, L2 strength 0.001 and gradient clipping at norm 5. Each origin starts with fresh seeded weights. The primary forecast averages all three seeds (0, 1 and 2) before any error is computed.

## 12. All model scores on the full panel

_Percentage difference in average currency RMSE relative to the random walk._

![Zero indicates the same error. Positive values in orange indicate higher error, and negative values in teal indicate lower error.](assets/neural_project_2026-12-01_appendix_panel.png)

Zero indicates the same error. Positive values in orange indicate higher error, and negative values in teal indicate lower error.

Compute each currency's root mean squared error across matched months, divide by its random-walk RMSE and average those ratios equally. Report the percentage difference from 1.00. The random walk forecasts zero cumulative return. A value of +2.44% means average proportional error is 2.44% higher.

The detailed summary contains unscaled RMSE and MAE, pooled error, direction counts and mean and median currency R². The per-currency R² is 100 × (1 minus model MSE divided by no-change MSE). All currency errors use the same realized return at the same origin for each model and seed.

## 13. All model scores by economy group

_Static IMF economy groups provide two views of the same forecasts._

![Percent differences from the random walk across 16 advanced and 23 emerging/developing currencies. The scale applies to both matrices.](assets/neural_project_2026-12-01_appendix_groups.png)

Percent differences from the random walk across 16 advanced and 23 emerging/developing currencies. The scale applies to both matrices.

The small negative entries in the emerging/developing block belong to elastic net and the currency mean. Identifying a small score advantage from these historical rows leaves uncertainty about its reliability and ability to carry forward.

## 14. Performance across dates and starting weights

_Historical origins from January 2010. Values here are RMSE ratios with 1.00 representing no change._

### Three-month period scores with credit

| Origins | Rows | Elastic net | Shared | Embedding | Individual |
| --- | --- | --- | --- | --- | --- |
| 2010-2014 | 2,291 | 1.002 | 1.041 | 1.010 | 1.068 |
| 2015-2019 | 2,340 | 1.013 | 1.039 | 1.073 | 1.073 |
| 2020-2026 | 3,002 | 1.009 | 1.012 | 1.042 | 1.040 |

Ratios are calculated within each block from forecasts made by the original dated fits. Neighboring long-horizon outcomes share months, and the final year has partial support.

### Neural score ranges across three initializations

| Horizon / credit | Shared net | Embedding net | Individual nets |
| --- | --- | --- | --- |
| 1m off | 1.018–1.052 | 1.016–1.043 | 1.052–1.059 |
| 1m on | 1.024–1.049 | 1.025–1.029 | 1.056–1.068 |
| 3m off | 1.033–1.065 | 1.019–1.061 | 1.083–1.090 |
| 3m on | 1.051–1.101 | 1.022–1.056 | 1.097–1.139 |
| 12m off | 1.065–1.151 | 1.044–1.132 | 1.263–1.376 |
| 12m on | 1.059–1.233 | 1.111–1.951 | 1.170–1.255 |

Seed ranges compare separate seeded fits. They measure sensitivity to initialization. The primary result uses the arithmetic mean of the three forecasts before scoring. The 12-month individual model without credit trains for one epoch, the choice made before 2010.

## 15. Direction and the Clark-West diagnostic

_Sign accuracy concerns correct directions. Clark-West compares adjusted squared losses._

| Procedure (3m, credit on) | Sign rate | Sign rows | CW median, lag 2 | CW median, lag 12 | Nominal / Holm < 5% |
| --- | --- | --- | --- | --- | --- |
| Random walk | n/a | 0 | n/a | n/a | n/a |
| Direct AR | 50.6% | 7,629 | -1.02 | -1.08 | 4 / 2 |
| Taylor proxy | 51.1% | 7,629 | 0.29 | 0.31 | 6 / 3 |
| Elastic net | 53.5% | 7,629 | 0.21 | 0.21 | n/a |
| Currency mean | 51.7% | 7,629 | -0.79 | -0.70 | n/a |
| Shared neural net | 51.0% | 7,629 | -0.25 | -0.29 | n/a |
| Embedding neural net | 54.5% | 7,629 | 0.67 | 0.62 | n/a |
| Individual neural nets | 52.5% | 7,629 | -0.05 | -0.07 | n/a |

Sign accuracy counts matching directions only when both realized and forecast changes exceed 1e-12 in absolute value. The random walk has no nonzero forecasts. At twelve months with credit, elastic net gets **60.9%** of directions right across 7,260 rows while its mean currency RMSE ratio is **1.018**. Directional accuracy ignores the size of an error; RMSE does not.

The Clark-West adjusted difference adds the squared gap between challenger and random-walk forecasts to the ordinary difference in squared errors. Positive values favor the challenger on the adjusted loss. HAC standard errors use a Bartlett kernel with lags of h minus 1, plus a fixed 12-month sensitivity. Calendar gaps preserve the time distance between observations.

The AR and Taylor regressions nest the zero forecast. Their one-sided reference tail areas are approximate, especially for recursive multi-step comparisons with several predictors. Holm correction is within a model, horizon and credit configuration across currencies. The adjusted statistics for elastic net and the neural nets are descriptive. [Clark and West (2007)](https://doi.org/10.1016/j.jeconom.2006.05.023).

> **Scope:** 51 targeted checks cover chronology, matched rows and model accounting. Dated fits honor release lags on revised histories. The repeated historical evaluation and pre-2010 budget choices bound the conclusions. Forecast error here excludes carry and trading costs.

## 16. References and reproduction

_Configuration, model fits and evaluation artifacts are recorded under the project root._

### Reproduce from the project root

| Command | Purpose |
| --- | --- |
| python scripts/run_neural_project.py | Prepare the matched panel, calibrate and resume or fit the six cases, then summarize. |
| python scripts/analyze_neural_project.py | Generate period and seed diagnostics, credit effects, and paired intervals. |
| python scripts/build_neural_project_report.py | Regenerate the PDF, detailed Markdown, figures and evidence hashes. |

The statistical bundle includes a manifest, matched predictions, per-currency and grouped scores, calibration histories, dated fit metadata, and coverage. The source settings are in config/neural_project.json and config/research_sample.json. Extended definitions are in docs/data/core_neural_methods_2026-12-01.md.

### Data and method references

[BIS bilateral exchange rates](https://data.bis.org/topics/XRU) · [BIS effective exchange rates](https://data.bis.org/topics/EER) · [BIS global liquidity indicators](https://data.bis.org/topics/GLI).

[Filippou, Rapach, Taylor and Zhou (2021), Exchange Rate Prediction with Machine Learning and a Smart Carry Trade Portfolio](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf). [Cheung, Chinn, Garcia Pascual and Zhang (2019), Exchange rate prediction redux](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf).

[Clark and West (2007), Approximately Normal Tests for Equal Predictive Accuracy in Nested Models](https://doi.org/10.1016/j.jeconom.2006.05.023). [Molodtsova and Papell (2012), Taylor Rule Exchange Rate Forecasting During the Financial Crisis](https://www.nber.org/system/files/working_papers/w18330/w18330.pdf).

Published artifacts include exact forecast-level predictions, currency metrics, dated fits, paired inference outputs and SHA-256 manifests for the source and rendered report.

