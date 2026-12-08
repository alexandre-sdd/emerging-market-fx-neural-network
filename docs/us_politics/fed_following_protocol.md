# Following the Fed vs independent policy: protocol

**Written:** 1 December 2026, before the features were built or any forecast
was computed. Answers the professor's open item "independent-vs-Fed moves".

## Features (per currency, known at the end of month t)

Policy rates enter at t − 1 with the one-month causal carry (ADR-001).
With Δ = 3-month change of the policy rate, in percentage points:

- `follow_beta`: slope of the domestic Δ on the US Δ over the trailing 60
  months (at least 36 observations). If the Fed barely moved in that window
  (s.d. of the US Δ below 0.05 pp, e.g. at the zero lower bound), the last
  valid estimate is carried forward.
- `followed_move`: `follow_beta` × US Δ, the part of the domestic move that
  tracks the Fed.
- `independent_move`: domestic Δ − `followed_move`, the part decided
  independently of the Fed.

Currencies without a BIS policy rate get missing values (training median plus
the screen's missing indicator).

## Design

- Baseline A_existing (pooled Ridge, canonical panel, credit on), screen
  preprocessing and penalty grid; model = baseline + the three features.
- Yearly refits from January 2010; penalty on the last 36 training origins
  with an h-month purge.

## Decision rule

The block counts as useful only if **both** hold at 3 months for the 34
currencies outside ARS, TRY, BRL, RON, RSD:

1. 2010–2026: R² change > 0 and one-sided Clark–West p < 0.05;
2. 2004–2009 (never used for evaluation; credit-off baseline, 24-month
   validation, as in the Fed-stance confirmation): R² change > 0.

Otherwise it is reported as not useful.

## Secondary, not used for the decision

1- and 12-month horizons; all 39 currencies; placebo with the three features
permuted across currencies within each month (100 draws), which keeps the
timing but breaks the link to each country.
