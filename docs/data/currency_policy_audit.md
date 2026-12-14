# Exchange-rate policy audit and dataset v2

17 November 2026. Scope: the **39 forecasting currencies**, January 1994–August
2026, plus **AED, HKD and SAR**, which exist in the raw BIS data but are excluded
from the original forecasting roster. This is a systematic regime/anchor coverage
audit, not a claim to have recovered every intervention or policy announcement.

The starting dataset encoded ten selected announcements for CNY, DKK, MYR and
CHF. The new `context-v2-policies` bundle adds a broader public-assertion block
and two pinned historical regime/anchor releases. The selected public ledger
now contains **42 records across 16 currencies**; 14 of those currencies are in
the forecasting roster. The original v1 outputs are preserved separately.

## What was missing and what was added

| Currency | Relevant policy | Before | Added or retained in v2 |
| --- | --- | --- | --- |
| CHF | CHF 1.20 per EUR floor, 2011–2015 | Introduction/removal already encoded | Retained; generalized the floor-level unit to local currency per EUR |
| CZK | CZK 27 per EUR floor, November 2013–April 2017 | Missing policy fields | Introduction, level and public termination; no termination backfilled into earlier rows |
| DKK | EUR-linked ERM II band | Exact parameters already encoded | Retained; general band and EUR-stability assertions added |
| BAM | Currency board, initially DEM-linked and subsequently EUR-linked | FX present; policy fields absent | IRR history plus a dated June 2018 confirmation of the board and fixed EUR parity |
| MKD | Nominal exchange-rate stability against DEM/EUR | FX present; policy fields absent | IRR history and a conservative May 2014 public EUR-stability assertion |
| MAD | Currency basket and widening fluctuation band | FX present; policy fields absent | 2015 basket weights, 2018 band widening and 2020 widening |
| SGD | Basket–band–crawl framework | FX/NEER present; policy fields absent | Selected dated policy statements, band-framework flag and explicit zero/positive appreciation-slope assertions |
| HUF | Crawling devaluation, then EUR band, then floating | Policy fields absent | 2001 crawl confirmation/future termination and 2008 abandonment of the band |
| RUB | Operational dual-currency basket band, later floating | Policy fields absent | IRR history and the November 2014 public band-abolition decision |
| MYR | USD peg, followed by managed float | Only the 2005 transition recorded | Current-peg confirmation from a March 1999 speech, followed by the existing 2005 exit; older peg months retained descriptively |
| CNY | Basket references and daily USD-parity bands | Six formal reforms already recorded | Retained and supplemented with general policy-family assertions; retrospective stabilization remains separate |
| THB | Fixed arrangement before the July 1997 float | FX present; policy fields absent | Historical classification and the officially documented public floating announcement |
| TWD | Managed floating | No policy fields; absent from IRR | Dated September 2011 CBC assertion; no fabricated IRR code or anchor |
| ARS | Convertibility, later arrangements and the 2025 moving USD band | Early peg months masked; no announcement fields | IRR history and the April 2025 band announcement; initial bounds are source parameters, not a static monthly series |
| HKD | USD currency board and convertibility zone | Raw data present; excluded from forecasting | Descriptive history and the May 2005 refinements; gradual weak-side adjustment is documented |
| SAR | USD parity | Raw data present; excluded from forecasting | Descriptive history and a conservatively dated May 2020 official confirmation |
| AED | USD link | Raw data present; excluded from forecasting | Historical IRR regime/anchor data; no invented dated public assertion |
| Other currencies | Floating, managed, crawling and other observed regimes | No systematic policy-history table | Complete available IRR rows/episodes for both pinned releases; no automatic promotion to forecasting features |

Czechia is the closest newly identified analogue to the Swiss floor. The
[7 November 2013 CNB statement](https://www.cnb.cz/en/monetary-policy/bank-board-decisions/CNB-Board-decisions-2013-1383829140000-00001/?tab=transcript)
sets the CZK 27/EUR commitment, and the
[6 April 2017 exit statement](https://www.cnb.cz/en/monetary-policy/exit-from-the-exchange-rate-commitment/)
ends it. Saved nine-month raw correlations with EUR average **0.983** over the
32 endpoints August 2014–March 2017, whose return windows exclude the introduction
month and end before the exit month. This is a descriptive, retrospectively
selected comparison, not a causal or predictive test.

Morocco provides a different mechanism: a basket with published weights and a
band. The [13 April 2015 ministry announcement](https://www.finances.gov.ma/fr/Pages/detail-actualite.aspx?fiche=2110)
sets EUR/USD weights to 60%/40%. The
[12 January 2018 announcement](https://www.finances.gov.ma/Es/Pages/detail-actualite.aspx?fiche=920)
widened the band to ±2.5%, effective 15 January; the
[6 March 2020 ministry release](https://www.finances.gov.ma/en/Pages/actualites.aspx)
announced ±5%, effective 9 March. Some IMF summaries use 6 March as the change
date. Both fall in the same monthly origin; the registry preserves the discrepancy.

Singapore's [official decision calendar](https://www.mas.gov.sg/monetary-policy/past-monetary-policy-decisions)
provides dates and qualitative changes to its effective-rate policy band. We
encode selected documented decisions. Numerical basket weights and band width
are undisclosed and stay missing. A zero appreciation slope means a level NEER
policy path; it does not mean zero volatility or a fixed SGD/USD rate.

The [2018 CBBH statement](https://cbbh.ba/press/ShowNews/1177),
[2011 Taiwan CBC statement](https://www.cbc.gov.tw/en/cp-448-39231-AC33A-2.html),
[2014 Bank of Russia release](https://www.cbr.ru/eng/press/PR/?file=10112014_122958eng_dkp2014-11-10T12_26_04.htm)
and [2025 BCRA announcement](https://www.bcra.gob.ar/en/news/inicio-de-la-fase-3-del-programa-economico/)
illustrate why a common generic peg flag would be inadequate. A currency board,
a discretionary managed float, the removal of an operational band and a moving
USD band are distinct policies.

## Forecasting inputs and historical interpretation

The primary monthly panel now has **43 predictor types: 39 local and 4 shared**.
Thirteen added local types represent currency boards, USD/EUR links, EUR
stability targets, floating/managed floating, crawling policy, NEER bands and
their zero-slope assertions, general band status, and published basket widths
and weights. Every field is optional and keeps an observed-value mask.

These are **last documented public assertions**. They enter at the later of
public availability and effect. A statement about a policy already in force
enters when that statement was published, rather than being backfilled to the
policy's historical inception. Examples:

- The CBBH June 2018 confirmation is not backdated to the mark's 1998 launch.
- The Taiwan September 2011 statement is not backdated to the earlier start of
  managed floating.
- The Macedonian speech was delivered in April 2014; the later verified BIS
  publication date in May is used conservatively.
- Hungary's August 2001 announcement terminates crawling only on its future
  effective date, 1 October.
- Initial Argentine bounds are recorded with their changing-band rule; we do
  not fill 2026 with the initial ARS1,000–1,400 limits.

Fields may remain stale between selected records. No record does not mean no
intervention or no policy. The selected public ledger is not a complete chronology.
The first forecasting experiment still compares small prespecified blocks; adding
43 columns to the dataset is not a recommendation to fit a large model on all of
them. The full v2 dataset has now been tested in the [matched Ridge/RFE follow-up](../reports/two_page_results_2026-11-17.md). Its announcement-only contribution has not been isolated; no announcement field entered the RFE refit subsets.

For historical coverage, we downloaded the regime classifications and anchor
workbooks directly from the
[Ilzetzki–Reinhart–Rogoff authors' data page](https://www.ilzetzki.com/irr-data):
the November 2021 stable release through December 2019 and October 2026 beta
through December 2025. Both versions and their own codebooks are preserved.

The tables contain **334 observed classification/anchor episodes across the two
releases**, including **180 in the beta release** on the audited sample. Episodes
from overlapping releases are not independent events. Forty of the 42 currencies
have a country mapping in these workbooks. Taiwan is absent, and the euro-area
aggregate is not assigned Germany's or another member's national history.
The 2026 months are left unclassified; no December 2025 label is carried forward.

IRR describes observed/de facto behaviour as well as declared arrangements.
An officially floating currency can receive a moving-band classification. An
IRR anchor is not automatically a legally announced peg or basket weight. The
classification may use future observations relative to its reference month.
**IRR codes, anchors and derived episodes are excluded from the forecasting
feature dictionary and tensors.** They are available in separate descriptive
tables for clustering interpretation and retrospective comparisons.

Across 12,413 overlapping currency-month cells with classifications in both
releases, 300 raw fine-code values and 274 anchor labels differ. Some code
definitions changed as well; these differences are not all new policy events.
This is why the releases are kept separate.

## Files and reproduction

```bash
.venv/bin/python -m pip install -r requirements/research.txt
.venv/bin/python scripts/download_regime_data.py
.venv/bin/python scripts/build_currency_policy_dataset.py --archive
```

The new bundle is `data/processed/forecast_dataset_v2/`, with a ZIP beside it.
The original `forecast_dataset_v1/` remains available. The core 39-currency
forecasting roster, raw sources, exclusions and targets are unchanged.

- `panel.csv` / `panel.parquet`, `monthly_local.parquet`, `monthly_global.parquet`:
  model-candidate inputs and observation flags; no IRR labels.
- `dataset.npz` and its metadata: 12-month sequences with fixed currency channels,
  training-fitted preprocessing, masks and 1/3/12-month targets.
- `currency_policy_audit.csv`: before/after policy encoding, raw availability,
  sample masks and historical coverage for every audited currency.
- `descriptive_policy_panel.parquet`: 42-currency raw FX, sample-mask status,
  latest-release IRR history and the dated public assertions. This table is
  explicitly marked descriptive, not a model input table.
- `descriptive_regime_history.parquet`, `historical_policy_episodes.csv`:
  both releases' complete available histories and contiguous episodes.
- `regime_history_metadata.json`, `irr_release_comparison.parquet`:
  explicit country mapping, version-specific codebooks, differences and hashes.
- `announcement_registry.csv`, `announcement_provenance.parquet`,
  `descriptive_announcement_provenance.parquet`: governing source events and
  availability months for the primary and extended universes.

Use the existing loader with `Path("data/processed/forecast_dataset_v2")` and
`feature_view="context"`. `feature_view="macro"` still selects the original ten
predictors. New optional policy fields do not change baseline eligibility. AED,
HKD and SAR stay outside the neural axis; their descriptive data allow a separate,
explicitly designed peg-retaining forecasting extension later.

## Currency-by-currency coverage

The table below is a snapshot of the generated audit. “Before/after” counts refer
to the selected public ledger, not all historical policy events. IRR counts use
the October 2026 beta release within January 1994–August 2026 (392 months).
No classifications extend past December 2025. Sample masks are existing
exclusions; the descriptive tables retain the underlying raw FX observations.

| Currency | Forecast sample | Selected public records, before → after | IRR-classified months (beta) | Ledger status |
| --- | --- | ---: | ---: | --- |
| AED | Outside roster | 0 → 0 | 384 | No selected public record |
| ARS | In roster; 97 masked months | 0 → 1 | 384 | New dated assertion(s) |
| AUD | In roster | 0 → 0 | 384 | No selected public record |
| BAM | In roster | 0 → 1 | 330 | New dated assertion(s) |
| BRL | In roster | 0 → 0 | 378 | No selected public record |
| CAD | In roster | 0 → 0 | 384 | No selected public record |
| CHF | In roster | 2 → 2 | 384 | Retained and enriched |
| CLP | In roster | 0 → 0 | 384 | No selected public record |
| CNY | In roster; 176 masked months | 6 → 6 | 384 | Retained and enriched |
| COP | In roster | 0 → 0 | 384 | No selected public record |
| CZK | In roster | 0 → 2 | 384 | New dated assertion(s) |
| DKK | In roster | 1 → 1 | 384 | Retained and enriched |
| DZD | In roster | 0 → 0 | 384 | No selected public record |
| EUR | In roster | 0 → 0 | 0 | No national IRR classification |
| GBP | In roster | 0 → 0 | 384 | No selected public record |
| HKD | Outside roster | 0 → 1 | 384 | New dated assertion(s) |
| HUF | In roster | 0 → 3 | 384 | New dated assertion(s) |
| IDR | In roster | 0 → 0 | 384 | No selected public record |
| ILS | In roster | 0 → 0 | 384 | No selected public record |
| INR | In roster | 0 → 0 | 384 | No selected public record |
| ISK | In roster | 0 → 0 | 384 | No selected public record |
| JPY | In roster | 0 → 0 | 384 | No selected public record |
| KRW | In roster | 0 → 0 | 384 | No selected public record |
| MAD | In roster | 0 → 3 | 384 | New dated assertion(s) |
| MKD | In roster | 0 → 1 | 384 | New dated assertion(s) |
| MXN | In roster | 0 → 0 | 384 | No selected public record |
| MYR | In roster; 83 masked months | 1 → 2 | 384 | New dated assertion(s) |
| NOK | In roster | 0 → 0 | 384 | No selected public record |
| NZD | In roster | 0 → 0 | 384 | No selected public record |
| PEN | In roster | 0 → 0 | 384 | No selected public record |
| PHP | In roster | 0 → 0 | 384 | No selected public record |
| PLN | In roster | 0 → 0 | 384 | No selected public record |
| RON | In roster | 0 → 0 | 384 | No selected public record |
| RSD | In roster | 0 → 0 | 384 | No selected public record |
| RUB | In roster | 0 → 1 | 381 | New dated assertion(s) |
| SAR | Outside roster | 0 → 1 | 384 | New dated assertion(s) |
| SEK | In roster | 0 → 0 | 384 | No selected public record |
| SGD | In roster | 0 → 15 | 384 | New dated assertion(s) |
| THB | In roster | 0 → 1 | 384 | New dated assertion(s) |
| TRY | In roster | 0 → 0 | 384 | No selected public record |
| TWD | In roster | 0 → 1 | 0 | New dated assertion(s); IRR unavailable |
| ZAR | In roster | 0 → 0 | 384 | No selected public record |

Download the [complete audit CSV](../../data/processed/forecast_dataset_v2/currency_policy_audit.csv)
or the [dataset ZIP](../../data/processed/forecast_dataset_v2.zip).

