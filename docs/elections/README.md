# National elections study

Do national elections help forecast a country's currency against the dollar?
Contributor: Nicolas Nèble. Follows the
[country geopolitical risk study](../country_risk/README.md).

**Short answer: no.** Two of the three conditions of the
[protocol](protocol.md), written before the run, fail.

## Reproduce

Download `ETAD_v_1_0_0.csv` (URL and SHA-256 in `config/elections.json`) to
`data/raw/etad/`, then:

```bash
python scripts/run_elections.py               # about 5 minutes, 12-core laptop
python -m pytest tests/test_elections.py
```

Code: `features/elections.py` (calendar and inputs),
`evaluation/election_study.py` (backtest and checks). Outputs:
`reports/elections/`. ETAD's terms of reuse are unclear, so its file is not
in the repository. The 50 elections of 2023-2026 that it lacks are in
`config/elections.json`; their dates were checked against Wikipedia's
national electoral calendars on 15 December 2026.

## Results

3 months, 34 currencies, wide penalty grid. Gains are R2 points against the
pooled Ridge reference model.

| Condition | Result | Met |
| --- | --- | --- |
| Gain on 2010-2026, Clark-West p < 0.025 | -0.14 (p = 0.73) | no |
| Gain on 2004-2009 > 0 | +0.12 (p = 0.15) | yes |
| Placebo p < 0.05 (shifted calendars, 200 draws) | 0.90 | no |

- The early gain is fragile: -0.47 with the original grid and about 0 without
  NOK or DKK.
- Counting only elections that choose the executive does not help: -0.13 on
  2010-2026, -0.34 on 2004-2009.
- **Power.** A depreciation of 3% in the 3 months after every election is
  detected in 20 draws of 20, 2% in 13, 1% in 6. Effects of 1-2% could be
  missed.

## A pattern in the past data (not a forecast)

The hypothesis was a fall after the vote. We see none: 0.0% per month in the
3 months after, for emerging currencies. Instead they **rise by 0.7% in the
election month** (p = 0.001), relative to the other currencies.

This is one of six coefficients examined, so it was stress-tested afterwards
(`election_month_checks.csv`). It survives dropping any country (weakest
without IDR: 0.5%, p = 0.003), capping extreme moves (0.6%, p = 0.001) and
shifted calendars (p = 0.01). But it faded: 1.1% in 1994-2009 (p = 0.002),
0.3% in 2010-2026 (p = 0.17). It uses actual election dates and full-sample
estimates, and was not tested as a forecast.

## Limitations

- Elections are rare: 174 votes in emerging currencies over 32 years.
- ETAD's schedule for votes held on time may have been fixed only a few
  months before.
- The inputs say when a vote happens, not who wins or how uncertain it is.
- Serbia's calendar before 2007 is incomplete (RSD is not scored).
- Both periods had already been used in the earlier studies.
