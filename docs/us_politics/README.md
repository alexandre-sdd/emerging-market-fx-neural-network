# US political and Fed context study

Do US politics or the Fed's policy stance help forecast dollar exchange rates
beyond the project's pooled Ridge reference model? Contributor: Nicolas Nèble.

Short answer: no. Party control, policy uncertainty and following the Fed
add nothing. The Fed-stance input improves 2010–2026 forecasts but reverses
on 2004–2009, a period never used for evaluation before, so it is not
confirmed. See "Results" below.

## Files

| Path | Role |
| --- | --- |
| `config/us_politics.json` | All settings: index URLs, lags, Taylor rule, follow-the-Fed window, horizons, samples, penalty grids, number of draws, seeds |
| `src/fx_forecasting/data/external_indices.py` | Download and read the EPU and GPR indices |
| `src/fx_forecasting/features/us_politics.py` | Builds the inputs (party control, uncertainty, Fed stance, follow-the-Fed) |
| `src/fx_forecasting/evaluation/context_expanding.py` | Yearly expanding-window version of the team's pooled Ridge screen |
| `src/fx_forecasting/evaluation/forecast_comparison.py` | R² against the random walk, Clark–West test, Holm correction, placebo p-value |
| `src/fx_forecasting/evaluation/us_politics_experiments.py` | The six experiments (one function each) |
| `scripts/build_us_political_features.py` | Writes the input tables to `data/external/` |
| `scripts/run_us_politics.py` | Runs the experiments, writes `reports/us_politics/<experiment>/` |
| `tests/test_us_politics.py` | Dates, lags, metrics, resampling, no look-ahead |
| `docs/us_politics/*_protocol.md` | Decision rules, each written before its run |

## Reproduce

Python 3.10+ (tested with 3.13.5), packages of `requirements/research.txt`
(`openpyxl` and `xlrd` read the two Excel files).

```bash
pip install -r requirements/research.txt && pip install -e .
python scripts/download_data.py          # BIS data (team pipeline)
python scripts/process_data.py           # data/ingested/
python scripts/build_us_political_features.py --download
python scripts/run_us_politics.py        # all experiments
python -m pytest tests/test_us_politics.py
```

`python scripts/run_us_politics.py <experiment>` runs one experiment;
`--quick` runs 2 placebo/noise draws only, to check the pipeline. The full
run takes about 15 minutes with 10 worker processes on an 11-core laptop,
of which `robustness` (1,440 resampled backtests) about 8 minutes. All seeds are
fixed (`config/us_politics.json`), so reruns give identical numbers.

## Data

| Input | Source | Timing at forecast month t |
| --- | --- | --- |
| Party control | Hand-coded from inauguration dates (20 January) and the majority of each Congress (3 January); 50-50 Senates follow the vice president's party and the June 2001 Jeffords switch | known at t |
| Policy uncertainty (EPU) | Baker, Bloom and Davis (2016), news-based index, policyuncertainty.com | t − 1 |
| Geopolitical risk (GPR) | Caldara and Iacoviello (2022), matteoiacoviello.com | t − 1 |
| US and domestic policy rates, US CPI | BIS WS_CBPOL and WS_LONG_CPI, as in the team panel | policy t − 1, inflation t − 2, one-month causal carry |

EPU and GPR are revised when newspaper archives change: the files are the
October 2026 download, not the values known at each date.

## Inputs

- **Party control (6):** Democratic president, House, Senate; divided
  government; first 12 months of a new president; months to the next
  federal election.
- **Uncertainty (3):** log EPU, 12-month change of log EPU, log GPR.
- **Fed stance (1):** Fed rate minus an inflation-only Taylor rule,
  2 + π + 0.5 (π − 2). BIS has no output gap, so that term is left out.
  Positive means the Fed is tighter than the rule.
- **Follow the Fed (3, per currency):** slope of the country's 3-month
  policy-rate change on the Fed's over the last 60 months (at least 36),
  carried forward while the Fed barely moves; the part of each move that
  follows the Fed (slope × Fed change) and the independent remainder.
  Currencies without a BIS policy rate get missing values.

## Method

- **Reference model:** the team's pooled Ridge context screen, model
  A_existing (local FX, real-exchange-rate, rate and inflation inputs, the
  dollar index and dollar credit, currency dummies; training-only median
  filling and scaling).
- **Test:** each block of US inputs is added to the reference model on its
  own.
- **Expanding window:** refit every January from 2010 on all past origins
  whose target is already observed; penalty chosen on the last 36 training
  origins with an h-month gap; forecasts for the next 12 origins.
- **Score:** out-of-sample R² against the random walk (no change). The gain
  is R²(model) − R²(reference) in percentage points, on the 34 currencies
  outside ARS, TRY, BRL, RON and RSD (high inflation dominates squared
  errors). Main horizon 3 months.
- **Significance:** one-sided Clark–West test for nested models, Newey–West
  variance with h lags; Holm correction when several blocks are tested.
- **Rules written before each run:** a block counts only if the gain is
  positive, significant, and still positive on 2004–2009 (credit-off
  reference model, because dollar credit starts in 2000; 24-month
  validation).

## Experiments

| Experiment | Question |
| --- | --- |
| `frozen_screen` | First screen: one fit to 2019, test 2023–2026 (superseded) |
| `robustness` | Yearly refits 2010–2026; placebo (shuffled years), noise, per-year and per-administration gains, coefficient signs |
| `fed_confirmation` | Does the Fed-stance gain hold on 2004–2009? |
| `fed_following` | Does following the Fed vs moving independently matter? Placebo: inputs permuted across currencies |
| `null_diagnostics` | Can the test detect a known synthetic signal? Does the penalty grid bind? |
| `interactions_timing` | Do the inputs work through EMDE status or rate differentials? Would removing all lags help? |

## Results

3-month horizon, 34 currencies, gain in R² points against the reference
model (`reports/us_politics/`):

| Block | 2010–2026, original grid | 2010–2026, wide grid | 2004–2009 | Verdict |
| --- | ---: | ---: | ---: | --- |
| Party control | −3.9 | −2.8 | | not useful |
| Uncertainty | −1.8 | −1.2 | | not useful |
| Fed stance | +3.1 (CW p 0.008, Holm 0.09) | +3.2 | −8.9 (original grid), −1.2 (wide grid) | not confirmed |
| Follow the Fed | −0.03 | −0.03 | −0.12 | not useful |
| Fed stance + interactions | | +4.5 (Holm p 0.002) | +0.5 (p 0.20) | passes the written rule, weak |

- The first screen (`frozen_screen`) showed +13 to +19 points at 3 months
  from one cutoff and 41 test months; yearly refits removed these gains.
- The Fed-stance coefficient is positive in the 2004–2008 refits and
  negative in every refit from 2009 on.
- Placebos: party control and uncertainty do no better than shuffled
  years; follow-the-Fed no better than inputs swapped across currencies.
- Positive control: currency-specific signals are detected from a true R²
  of 0.25%, signals common to all currencies only from about 4%.
- The original penalty grid binds (Fed stance picks the largest penalty in
  every refit); the wide grid gives the same conclusions.
- Removing all publication lags does not create a gain.
- Correction (December 2026): an earlier version of the follow-the-Fed
  inputs kept BRL policy rates from before the July 1994 launch of the real.
  Only 2004–2009 runs use those rows; the fix moved Fed stance +
  interactions on 2004–2009 from −1.1 to +0.5.

## Limitations

- **Power:** an input common to all currencies on a date (all US inputs
  except follow-the-Fed) shifts every forecast together. The positive
  control shows such an input must explain about 1–4% of the variance
  before the test reliably detects it; currency-specific inputs are
  detected from about 0.25%.
- **Development evidence:** the 2010–2026 months had been inspected before
  these tests; 2004–2009 is the only clean check, and it is short (6 years,
  credit-off reference model).
- **Revised data:** BIS histories and the two indices are latest vintages,
  with conservative lags, not real-time data.
- **Linear model only:** the tests use the pooled Ridge screen, not the
  neural networks.

## Next steps

- Test the Fed-stance input in the neural networks only if a longer clean
  period becomes available; on current evidence it is regime-specific.
- Follow-the-Fed inputs could be re-estimated with daily policy decisions
  instead of monthly rates.
