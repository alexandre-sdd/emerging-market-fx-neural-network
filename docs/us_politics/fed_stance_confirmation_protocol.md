# Fed stance: confirmation protocol

**Written:** 1 December 2026, before any forecast of this test was computed.

## Hypothesis

Adding the Fed stance input (`fed_taylor_gap`: US policy rate minus the
inflation-only Taylor rule 2 + π + 0.5 (π − 2), policy rate at t − 1, US
inflation at t − 2) to the pooled Ridge baseline lowers 3-month forecast
error for the 34 currencies outside ARS, TRY, BRL, RON, RSD.

## Why a new period

The lead came from 2010–2026 after 12 block × horizon comparisons. All
earlier evaluations scored origins from January 2010 onwards, so origins
before 2010 have never been used to evaluate any model.

## Design

- Data: canonical panel (`build_feature_panel`), unchanged.
- Baseline: A_existing without the two USD-credit inputs ("credit off"),
  because credit growth only exists from mid-2001. Rows need the mandatory
  local inputs and the USD index change; first usable origin 1999-03.
- Model: baseline + `fed_taylor_gap`. Nothing else is added or tuned.
- Confirmation window: forecast origins 2004-01 to 2009-12.
- Refit every January 2004–2009 on origins whose 3-month outcome is known;
  penalty from the screen's grid, chosen on the last 24 training origins
  (36 is not possible with history from 1999), with a 3-month purge.

## Decision rule (primary test only)

Confirmed if both hold on the confirmation window, 34 currencies, 3 months:
1. R² change vs the baseline is positive;
2. one-sided Clark–West p < 0.05 (Newey–West, lag 3).

Otherwise: not confirmed. No other result can change this verdict.

## Secondary, reported but not used for the decision

1- and 12-month horizons; all 39 currencies; a placebo with 100 shuffles of
the Fed series' calendar years (primary test); the same no-credit design on
2010–2026 for consistency with the earlier result.
