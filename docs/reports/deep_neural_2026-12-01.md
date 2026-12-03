# FX forecasting: weekly presentation briefing

1 December 2026 | 4 pages | LaTeX report; Seaborn plots

## Page 1: Depth helps individual networks

But none of the 18 deeper-model averages beats the no-change forecast.

> Individual networks improve on both the original and wider controls in all six settings. Shared and embedding gains are mixed. Extra depth has not established a forecasting advantage over no change or elastic net.

![Blue: shared; teal: embedding; orange: individual. Faint/hatched: original 8 or wider 16 units; solid: selected deeper layout. Zero = no change. Dashed gray = elastic net. Lower bars are better.](assets/deep_neural_2026-12-01_bars.png)

Blue: shared; teal: embedding; orange: individual. Faint/hatched: original 8 or wider 16 units; solid: selected deeper layout. Zero = no change. Dashed gray = elastic net. Lower bars are better.

Each bar is the mean of currency-level model/RW RMSE ratios, expressed as extra error. +5% means 5% more error than no change. This is not R-squared. The comparison uses identical targets and forecast dates within each horizon.

Deeper models beat no change in 0/18 full-panel comparisons. They improve on their matching eight-unit model in 9/18 and on the 16-unit control in 10/18. Eighteen comparisons = three designs × three horizons × two credit settings. These are observed rankings, not independent statistical tests.

## Page 2: More layers, same information

Only depth and width change; each setting still averages three independently seeded forecasts.

| Design | Original | Width control | Depth candidates |
| --- | --- | --- | --- |
| Shared / individual | 8 → 1 | 16 → 1 | 16 → 8 → 1; 16 → 8 → 4 → 1 |
| Embedding | Same layers + tag | Same layers + tag | Same layers + two learned currency values |

Shared uses one common network. Embedding adds a two-number currency tag to that common network. Individual fits separate weights per currency. All hidden layers use tanh; the output is linear. These remain row-wise models, not a joint forecast using the histories of every currency at once.

$$
\mathbf h_1=\tanh(W_1\mathbf z+\mathbf b_1),\quad \mathbf h_2=\tanh(W_2\mathbf h_1+\mathbf b_2),\quad \widehat y=\mathbf w_3^{\mathsf T}\mathbf h_2+b_3
$$

Here z is 12 input channels without credit, or 14 with credit. The embedding model adds two channels. Credit is USD credit stock and annual growth, lagged two quarters. It tests dollar financing information, as required by the project brief.

### Selected hidden widths / fixed epoch budget

| Horizon / credit | Shared | Embedding | Individual |
| --- | --- | --- | --- |
| 1m / off | 16 → 8 / 3 ep | 16 → 8 / 9 ep | 16 → 8 → 4 / 4 ep |
| 1m / on | 16 → 8 → 4 / 1 ep | 16 → 8 / 9 ep | 16 → 8 → 4 / 6 ep |
| 3m / off | 16 → 8 / 2 ep | 16 → 8 → 4 / 1 ep | 16 → 8 → 4 / 2 ep |
| 3m / on | 16 → 8 → 4 / 1 ep | 16 → 8 → 4 / 1 ep | 16 → 8 / 2 ep |
| 12m / off | 16 → 8 / 1 ep | 16 → 8 / 11 ep | 16 → 8 → 4 / 1 ep |
| 12m / on | 16 → 8 → 4 / 1 ep | 16 → 8 / 1 ep | 16 → 8 / 3 ep |

Training targets end by December 2007. Validation starts January 2008, with target endpoints no later than December 2009. For each candidate, the median best epoch across three seeds fixes its budget. Refitting at that budget determines validation score; the lower-scoring deep candidate is kept. The 16-unit control is always retained.

> Yes: validation governs the individual networks too. They share one selected layout and epoch budget per horizon/credit setting, selected across supported currencies; weights are fitted separately. This is not 39 independently tuned validation searches.

Monthly expanding refits use only matured targets; preprocessing is fitted anew on training rows. Adam 0.01, L2 0.001, clip 5, max 80 epochs, patience 10. Shared, credit-off parameter counts: 113 (8), 225 (16), 353 (16 → 8), 385 (16 → 8 → 4). This does not fully isolate depth from capacity.

## Page 3: What the comparison supports

Equal currency weighting prevents the most volatile currencies from dominating the headline.

| Horizon / credit | Deep shared | Deep embedding | Deep individual | Elastic net |
| --- | --- | --- | --- | --- |
| 1m / off | +1.48% | +1.80% | +2.45% | +0.72% |
| 1m / on | +14.42% | +1.95% | +2.19% | +0.30% |
| 3m / off | +2.90% | +10.15% | +3.48% | +0.41% |
| 3m / on | +15.48% | +4.49% | +4.42% | +0.58% |
| 12m / off | +5.98% | +8.46% | +8.51% | +3.23% |
| 12m / on | +11.63% | +2.07% | +5.43% | +1.79% |

All entries: extra RMSE versus no change. Negative is better. Models were selected before the deeper-model forecasts were evaluated, using the previously specified validation rule.

| Design | Lower than original | Lower than wider | 95% interval below 0 vs original |
| --- | --- | --- | --- |
| Shared | 2/6 | 0/6 | 0/6 |
| Embedding | 1/6 | 4/6 | 1/6 |
| Individual | 6/6 | 6/6 | 3/6 |

Each count is out of six horizon/credit settings. The last column counts paired intervals wholly favoring depth. Intervals use 300 paired 12-month calendar-block draws, resampling currencies together. Conditional on fitted forecasts and selection; no multiple-comparison adjustment.

> Depth beats pooled elastic net in 0/18 full-panel comparisons. A lower bar than the original network establishes an observed improvement for that comparison; it does not establish a useful or statistically reliable forecasting advantage.

This is a historical development follow-up: the post-2010 period had already been inspected. Revised historical inputs also prevent a real-time performance claim. Keep the original experiment as the baseline and do not choose more layers, epochs or features from these evaluation results.

39 currencies (16 advanced, 23 EMDE). Same original policy exclusions. Each procedure: 7,715 scored rows at 1m; 7,633 at 3m; 7,260 at 12m. Latest origins: July 2026, May 2026 and August 2025 respectively. Group, currency, pooled-error and seed results are saved with the full evidence bundle.

## Page 4: Validation still matters with depth

A bounded capacity test, not a search until a positive result appears.

![12-month, credit-off individual-network calibration, all three seeds. Blue: training MSE; dashed orange: validation MSE; dots: best validation epochs. Both exclude L2 and use the same target scaling.](assets/deep_neural_2026-12-01_training.png)

12-month, credit-off individual-network calibration, all three seeds. Blue: training MSE; dashed orange: validation MSE; dots: best validation epochs. Both exclude L2 and use the same target scaling.

| Horizon / credit | Group | Deep shared | Deep embedding | Deep individual |
| --- | --- | --- | --- | --- |
| 1m / off | Advanced | +2.09% | +3.05% | +3.58% |
| 1m / off | EMDE | +1.06% | +0.94% | +1.67% |
| 1m / on | Advanced | +15.62% | +2.77% | +3.34% |
| 1m / on | EMDE | +13.58% | +1.38% | +1.39% |
| 3m / off | Advanced | +4.16% | +12.08% | +5.78% |
| 3m / off | EMDE | +2.03% | +8.80% | +1.88% |
| 3m / on | Advanced | +19.15% | +6.39% | +5.32% |
| 3m / on | EMDE | +12.93% | +3.18% | +3.79% |
| 12m / off | Advanced | +7.20% | +11.79% | +11.43% |
| 12m / off | EMDE | +5.12% | +6.14% | +6.48% |
| 12m / on | Advanced | +17.90% | +3.83% | +7.14% |
| 12m / on | EMDE | +7.27% | +0.85% | +4.24% |

Group results use each group's own equal-currency mean. EMDE means emerging and developing currencies. At 12m with credit, the deep individual model has 4.4% lower pooled error, but 5.4% higher equal-currency error and improves only 6/39 currencies. The pooled gain is not a broad gain.

> Initialization matters: one-month shared model with credit has extra error of +4.2% to +58.8% across individual seeds. The three-seed ensemble is +14.4%. One-epoch budgets leave substantial initialization sensitivity; these results do not isolate overfitting from undertraining.

Next: define a training-only budget/stability check before another historical comparison. Keep the simple benchmarks. A future or otherwise uninspected holdout is needed for independent validation; direction and portfolio claims need their own tests.


Reproduce: `scripts/run_deep_neural.py --calibrate-all`, six `--case H:C` runs, `--summarize`, then `scripts/build_deep_neural_report.py`. Configuration: `config/deep_neural.json`. Evidence: `reports/forecasting/deep_neural_2026-12-01/manifest.json`.
