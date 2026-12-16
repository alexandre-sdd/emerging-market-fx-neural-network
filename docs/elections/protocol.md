# National elections: protocol

**Written:** 15 December 2026, before the inputs were built or any forecast
or exchange-rate change around elections was computed. Only the election
calendar itself had been inspected.

## Question

Do national elections help forecast a country's currency against the dollar?
Hypothesis (Stein and Streb, 2004): incumbents support the currency before
a vote and it weakens afterwards, more so in emerging markets.

## Elections

- ETAD v1.0.0 (Higashijima, Shimizu, Washida and Yanai, 2025): held date and
  originally scheduled date, 1945-2023. Elections it misses in 2023 and those
  of 2024-2026 are added in `config/elections.json`, each with its source.
- Counted: every lower-house election, and presidential elections where the
  president holds executive power. Elections of mainly ceremonial presidents
  (CZE, ISL, MKD, SGP, SRB) are left out. First round and first voting day.
  Elections of the same country in the same month count once.
- CNY: no direct national election, so the inputs are 0, not missing.
- EUR: mean of Germany, France, Italy and Spain (0.25 per country).

## Inputs (known at the end of month t)

- `election_soon`: 1 if an election is *scheduled* in months t+1 to t+3 and
  has not been held yet. The legal schedule is used, never the actual date of
  a snap election, so early elections do not leak. When ETAD marks an
  election as early but gives no earlier schedule, the input stays 0.
- `election_recent`: 1 if an election was *held* in months t-2 to t.
- both multiplied by the emerging-market indicator.

Limit: ETAD's schedule for votes held "on time" is the date finally chosen,
which may have been fixed only a few months before.

## Design

Same as the country risk study: pooled Ridge reference model, the four inputs
added together, refit every January, wide penalty grid, 34 currencies scored
(ARS, TRY, BRL, RON, RSD in training only).

## Decision rule

3-month horizon, 34 currencies. **Useful** only if all hold:

1. 2010-2026: gain in R2 > 0 and one-sided Clark-West p < 0.025 (0.05 halved,
   because this is the second country-level idea tested);
2. 2004-2009 (no dollar credit, 24 validation months): gain > 0;
3. 2010-2026: placebo p < 0.05. Placebo: each currency's inputs are shifted
   in time by a random number of months (wrapping around), 200 draws. The
   frequency of elections is kept, their timing is broken.

Both periods have already been used for other inputs, so a pass would be a
lead, not proof.

## Secondary, not used for the decision

- 1- and 12-month horizons, original grid, 39 currencies, emerging and
  advanced separately, dropping one currency at a time.
- Only elections that choose the executive (presidential in presidential
  systems, lower house otherwise).
- Average exchange-rate change around elections, in sample, 1994-2026, 34
  currencies: regression of the monthly change on "1-3 months before the held
  date", "election month" and "1-3 months after", with currency and month
  fixed effects and standard errors clustered by month, for emerging and
  advanced currencies. Describes the pattern; not a forecast.
- Power: the same test on shifted calendars where a depreciation of 1%, 2% or
  3% over the 3 months after each election was added to the data, 20 draws
  each.
