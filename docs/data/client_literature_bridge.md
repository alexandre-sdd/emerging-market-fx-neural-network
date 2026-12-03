# Client literature and the next forecasting test

30 November 2026. This connects the client's starting references to the available
dataset. It is a method comparison, not a numerical replication.

| Reference | What it contributes | What we can test now |
| --- | --- | --- |
| Filippou, Rapach, Taylor and Zhou (2021), *Exchange Rate Prediction with Machine Learning and a Smart Carry Trade Portfolio* | Country characteristics interacted with global conditions; regularization; evaluation against no change | Two interactions using existing domestic fundamentals and a monthly FX-stress proxy; matched Ridge and elastic-net comparisons |
| Cheung, Chinn, Garcia Pascual and Zhang (2019), *Exchange rate prediction redux: New models, new data, new currencies*, JIMF 95, 332-362 | Random-walk benchmark; forecast performance can differ across horizons, currencies and metrics | Retain no change, report per-currency errors and directional accuracy, and keep the three-month primary horizon fixed |
| Clark and West (2007), *Approximately normal tests for equal predictive accuracy in nested models*, JoE 138, 291-311 | Adjusted forecast-error comparisons for appropriately specified nested models | Document the nesting and estimation assumptions before adding formal test p-values; use conditional paired time-block intervals for this exploratory tuned panel |

Primary sources: [2021 working paper](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf),
[2019 author copy](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf),
[2007 author copy](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf).
The first reference is pinned to the July 2, 2021 draft provided as the starting
literature; its historical “forthcoming” citation is not treated as a publication
date for the experiment.

## A small, reproducible experiment for tonight

The [frozen specification](../../config/literature_quick_win.json) asks two
questions using the existing source snapshot through August 2026:

1. Do dated policy-announcement fields help when added alone or alongside the
   three rolling-correlation summaries? This isolates them from the other v2
   additions that previously changed together.
2. Do the domestic-US policy-rate and inflation differentials help more when
   multiplied by a common market-stress measure? Include that stress measure
   by itself as a control, so its effect is separate from the interactions.

Our stress measure is the cross-currency median absolute monthly FX log change,
requiring at least 20 observed currencies. It uses information through the
forecast month only. It is a monthly proxy, not the paper's daily global-volatility
measure or AR innovation. An interaction stays missing when either input is
unknown; preprocessing is fitted only on mature training observations.

The comparisons keep the original 39 currencies, three-month target, three
chronological folds, scored observations and original held-out return units.
They add no new external downloads to the predictor dataset. Each penalty is
selected on the preceding tuning period. A no-change forecast and each
currency's training mean remain explicit controls. Directional accuracy excludes
zero actual/predicted moves and is accompanied by its scored count; no change
therefore has no directional signal.

This is an adaptation using available data. It does not reproduce the first
paper's full predictor set, daily measures, one-month forecasts, country-specific
standardization, zero-intercept restriction, ERIC tuning or monthly recursive
refits. The policy-rate differential is not an investable funding-rate series;
no carry-trade profitability is inferred from these forecast errors.

## What counts as progress

The useful outcome is a complete favorable-or-unfavorable result on the two
questions, with the baseline reproduced and all forecasts scored on the same
observations. Existing evaluation periods have already been inspected, so this
is development evidence. A positive point estimate alone is not a confirmed
gain, and an off-the-shelf Clark-West p-value is not automatically valid for
tuned, penalized panel forecasts.

Run `.venv/bin/python scripts/run_literature_quick_win.py` with the existing
dated input bundle. The experiment exports predictions, per-currency error and
direction scores, tuning choices, coverage, fitted coefficients, conditional
intervals and source/output hashes under
`reports/forecasting/literature_screen_2026-11-30/`.
