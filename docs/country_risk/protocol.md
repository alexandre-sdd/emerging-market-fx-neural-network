# Country geopolitical risk: protocol

**Written:** 15 December 2026, before the inputs were built or any forecast
was computed. Only the coverage, zeros and range of the raw risk series had
been looked at, never their relation with exchange rates.

## Question

Does geopolitical risk *in a given country* help forecast its currency
against the dollar? The team has only used the world index (GPR), which is
the same for all currencies on a date. Here each currency gets its own
country's index (GPRC, Caldara and Iacoviello, 2022): the share of articles
in ten US, UK and Canadian newspapers that mention geopolitical tensions
together with that country.

## Coverage

28 currencies have their own country series. EUR uses the simple mean of the
eight euro-area members in the file (BE, DE, ES, FI, FR, IT, NL, PT). Ten
currencies have none: DZD, BAM, CZK, ISK, MAD, NZD, MKD, RON, RSD, SGD. They
get missing values, handled by the reference model's training median and
missing indicator.

## Inputs (known at the end of month t, index of month t - 1)

x = log(0.01 + share in percent); the 0.01 keeps months with no article.
m = mean of x over the last 3 months. The normal level and spread are the
mean and standard deviation of x over the 60 months before those 3 months.

- `cgpr_level`: (m - normal level) / spread.
- `cgpr_rise`: (m - m three months earlier) / spread.
- `cgpr_vs_world`: `cgpr_level` minus the same measure for the world index.

## Design

Same as the US politics study: pooled Ridge reference model (A_existing),
the three inputs added together, refit every January, penalty chosen on the
last training months with an h-month gap, 34 currencies scored (ARS, TRY,
BRL, RON, RSD stay in training only). The penalty grid is the wide one
(0.0001 to 100) because the earlier diagnostics showed the original binds.

## Decision rule

3-month horizon, 34 currencies. The block is **useful** only if all hold:

1. 2010-2026: gain in R2 > 0 and one-sided Clark-West p < 0.05;
2. 2004-2009 (no dollar credit, 24 validation months): gain > 0;
3. 2010-2026: placebo p < 0.05. Placebo: each covered currency receives the
   whole history of another covered country, 200 draws. Timing, persistence
   and the world component are kept; only the link to the country is broken.

Caveat stated in advance: both periods have already been used in the US
politics study, for other inputs. A pass would be a lead, not proof.

## Secondary, not used for the decision

- 1- and 12-month horizons; original grid; all 39 currencies; the covered
  currencies only; emerging and advanced currencies separately.
- Gain after dropping one currency at a time (RUB and ILS are the obvious
  candidates for driving a result).
- No lag (index of month t), as an upper bound.
- Positive control: a synthetic input of known strength, for covered
  currencies only, to know which effect size this test can detect.
- Same-month link, not a forecast: monthly exchange-rate change on the
  change in the country's risk in that month, currency and month fixed
  effects, standard errors clustered by month.
