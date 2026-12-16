# Country geopolitical risk study

Does geopolitical risk in a given country help forecast its currency against
the dollar? Contributor: Nicolas Nèble. Follows the
[US politics study](../us_politics/README.md), which used only inputs common
to all currencies.

**Short answer: no.** The block fails the three conditions of the
[protocol](protocol.md), written before the run.

## Reproduce

```bash
python scripts/build_us_political_features.py --download   # GPR workbook
python scripts/run_country_risk.py --convert               # about 3 minutes, 12-core laptop
python -m pytest tests/test_country_risk.py
```

Settings: `config/country_risk.json`; evaluation periods, samples and
penalty grids: `config/us_politics.json`. Code:
`features/country_risk.py` (inputs), `evaluation/country_risk_study.py`
(backtest and checks). Outputs: `reports/country_risk/`. The workbook used was
downloaded on 17 November 2026 (data to October 2026).

## Results

3 months, 34 currencies, wide penalty grid. Gains are R2 points against the
pooled Ridge reference model.

| Condition | Result | Met |
| --- | --- | --- |
| Gain on 2010-2026, Clark-West p < 0.05 | -1.2 (p = 0.89) | no |
| Gain on 2004-2009 > 0 | -0.9 | no |
| Placebo p < 0.05 (countries swapped, 200 draws) | 0.95 | no |

- **Same sign elsewhere.** On 2010-2026 the gain is negative at 1, 3 and 12
  months, on both grids, and for emerging, advanced and covered currencies.
  Dropping any one currency, RUB and ILS included, leaves it negative in
  both periods.
- **One exception, not a result.** At 12 months on 2004-2009 the gain is +3.5
  with the wide grid (p = 0.10) but -1.9 with the original grid, and -2.6 on
  2010-2026.
- **Not a lag problem.** Using the index of month t itself still gives -0.9
  on 2010-2026.
- **Power.** A synthetic input explaining 1% of the variance is detected in 8
  draws of 10, 4% in 10 of 10, 0.25% in 5 of 10. Effects below about 1%
  cannot be ruled out.
- **Same-month link (not a forecast).** When a country's risk rises by one
  standard deviation, its currency loses about 0.07% in the same month (p =
  0.03), against typical monthly moves of 2.9%. This is fragile: p rises to
  0.05 without RUB and 0.10 without ZAR.

## Limitations

- The index counts articles in US, UK and Canadian newspapers: small
  countries are rarely mentioned, so their series are noisy.
- Ten currencies have no country series (listed in the protocol).
- Latest revised index, not real-time values.
- Both periods had already been used in the US politics study.
- Linear pooled model only.
