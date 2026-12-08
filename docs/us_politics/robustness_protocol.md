# US political block: robustness protocol

**Written:** 17 November 2026, before the yearly-refit run. Implemented by
`run_robustness` in `src/fx_forecasting/evaluation/us_politics_experiments.py`.

## Why

The first screen (`run_frozen_screen`: one fit to December 2019, test
2023–2026) gave large gains for the political inputs (up to +19 R² points at
3 months). A single cutoff and 41 test months are too few to trust that.

## Design

- Baseline A_existing and every variant use the canonical panel and the
  screen's preprocessing and penalty grid, refitted every January 2010–2026
  (`context_expanding.run_expanding_screen`).
- **Primary test:** "all political" (party control + uncertainty + Fed
  stance) vs A_existing, 3-month horizon, 34 currencies (ARS, TRY, BRL, RON,
  RSD left out).
- Secondary: each block on its own, the 1- and 12-month horizons, all 39
  currencies. Holm correction over the 12 block × horizon Clark–West tests
  (34-currency sample).

## Checks, for every block and horizon

- R² change vs the baseline and nested Clark–West test (Newey–West, lag h).
- Contribution of each test year to the gain, and the gain after dropping
  the test months of one administration at a time.
- Placebo: the political series' calendar years are shuffled (whole
  12-month blocks, all political columns together), the full backtest is
  rerun, 100 times. Placebo p = share of shuffles with a gain at least as
  large as the real one.
- Noise: Gaussian noise of 0.5 standard deviation added to the political
  inputs, 20 draws.
- Sign of each political coefficient across the 17 refits.
