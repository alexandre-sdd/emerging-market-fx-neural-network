# Expanded FX forecasting dataset

**Policy follow-up:** [the currency-policy audit](currency_policy_audit.md) documents
the newer `context-v2-policies` bundle, with 43 predictor types, a 42-currency
coverage audit and separate retrospective regime/anchor histories. This page
describes the original 30-predictor v1 bundle, which remains available.

The `context-v1` dataset combines the original BIS inputs and the implemented
correlation/policy research in one reproducible export. It contains 39 currencies,
January 1994–August 2026, on a complete grid of 15,288 currency-month rows.
Missing values remain visible. Rows are not necessarily eligible training cases.

Build it from the existing local BIS snapshot:

```bash
.venv/bin/python scripts/build_forecast_dataset.py
# Include the shareable ZIP beside the output folder:
.venv/bin/python scripts/build_forecast_dataset.py --archive
```

Outputs live in `data/processed/forecast_dataset_v1/` and remain ignored by Git.
Code, feature definitions and settings are versioned. The build recomputes features
and memberships from the source snapshot; it does not depend on cached reports.
Run choices are in [forecast_dataset.json](../../config/forecast_dataset.json).

## Predictors

| Block | Local | Shared | Content |
| --- | ---: | ---: | --- |
| Baseline | 7 | 3 | FX changes over 1/3/12 months, volatility, REER gap, policy/inflation differentials; USD NEER and credit |
| Domestic NEER | 1 | 0 | One-month log change, with a one-month reference lag |
| Correlation | 3 | 0 | Nine-month correlations with EUR, CNY and fixed-group peers |
| Policy changes | 2 | 1 | Domestic/US monthly changes and three-month differential change |
| Correlation flags | 6 | 0 | Training-fitted low/high flags for the three correlations |
| Selected announcements | 7 | 0 | Last documented basket/band/floor assertions and selected-registry recency |
| **Total** | **26** | **4** | **30 predictor types, before observation and carry masks** |

Shared predictors have the same value across currencies in a month. Their copies
are not distinct country-specific information. Correlation flags encode the same
information as the continuous descriptors; feature blocks permit later ablations.
The dataset itself makes no claim that all 30 improve forecasts.

The generated `feature_dictionary.csv` and `.json` describe each feature's scope,
units, formula, source, availability rule, optional status and economic nature.
`feature_coverage.csv` reports coverage by split; `feature_coverage_by_currency.csv`
shows the local coverage separately for each currency.

## Files and use

- `panel.csv` / `panel.parquet`: unscaled predictors, observation flags, splits,
  and split-mature 1/3/12-month targets with endpoints. The predictor dictionary
  excludes targets and metadata; do not train on every numeric column.
- `monthly_local.parquet`, `monthly_global.parquet`, `monthly_targets.parquet`:
  aligned tables, with globals stored once per month.
- `dataset.npz`, `dataset_metadata.json`, `groups.json`: 12-month neural sequences,
  fixed currency channels, training-only preprocessing and explicit masks.
- `local_provenance.parquet`, `global_provenance.parquet`,
  `announcement_provenance.parquet`: source/reference/carry information and the
  governing announcement ID/availability month for each announcement field.
- `source_monthly_local.parquet`, `source_monthly_global.parquet`,
  `source_quarterly_credit.parquet`: source levels. The local view retains observed
  peg periods on the 39-currency roster and respects currency launches. Credit
  retains its native quarterly dates and units. These are descriptive source
  tables, separate from forecasting inputs and targets.
- `sequence_counts.csv`, `eligibility.parquet`: actual usable sequence origins.
- `manifest.json`, `validation.json`, source/settings copies: content hashes,
  software versions and build-time consistency results.

After installing the project (`python -m pip install -e .`), load sequences with:

```python
from pathlib import Path
from fx_forecasting.data.neural_dataset import load_cluster_dataset

path = Path("data/processed/forecast_dataset_v1")
batch = load_cluster_dataset(
    path, method="all", k=1, split="train", horizon=3,
    feature_view="context",
)
# batch.X_local: (origins, 12, 39, 26)
# batch.X_global: (origins, 12, 4)
# Use X_local_mask, X_global_mask, X_local_carried and Y_mask with these values.
```

Use `feature_view="macro"` for the original seven local/three global baseline,
or `"fx"` for FX history alone. `method="adjusted_average", k=3, cluster=0`
selects one fixed group. The new context fields are optional: missing context
cannot remove a baseline-eligible origin. The loader's credit switch removes
the credit inputs while retaining the other selected global features.

All added inputs use training-median imputation with an observed-value mask;
that replacement is a numerical input convention, not a known economic state.
Original mandatory missing inputs remain zero placeholders with false masks.
Preprocessing ends in December 2019; validation ends in December 2022. Labels
crossing a split endpoint remain missing in both tables and tensors. The default
all-currency, three-month complete-input view has 88 training, 33 validation and
41 test origins. More currency-month rows do not create more independent months.

## Announcement scope and interpretation

The [registry](../../config/currency_arrangement_events.json) contains ten selected
CNY, DKK, MYR and CHF announcements. Feature updates are explicit in the dataset
settings. Sources include [the ECB's dated ERM II parameters](https://www.ecb.europa.eu/press/pr/date/1998/html/pr981231_3.en.html),
[BNM's managed-float announcement](https://www.bnm.gov.my/-/malaysia-adopts-a-managed-float-for-the-ringgit-exchange-rate)
and [the SNB's floor termination announcement](https://www.snb.ch/en/publications/communication/press-releases/2015/pre_20150115).
The floor is distinct from a symmetric band. The registry preserves the underlying
sources and dating limitations for all ten records.

These fields mean **last documented public assertion**, rather than a complete
classification of the currently effective regime. Each field stays unknown until
an explicit update. A state update waits for both public availability and effect;
announcement recency can become known before effect. Later termination is applied
only when public, never attached to the introduction in advance. It clears the
floor level while setting the last-announced floor-active flag to zero.

Last assertions persist until an explicit update and can be stale. The recency
fields concern only the selected registry; zero does not establish that no other
event occurred. A basket-reference announcement does not establish fixed basket
weights or realized flexibility. Unrecorded currencies/fields remain unknown.
Coverage is sparse; this block is exploratory and should be ablated separately.

The original retrospective peg exclusions remain in forecasting inputs/targets.
Source-level views retain those observations for descriptive research. No new
intervention, IMF/debt, political or external market/trade series is silently
substituted for missing sources from the separate 35-predictor study.

The source snapshot uses revised historical data and conservative reference lags,
not vintage release histories. Fixed groups and correlation thresholds are fitted
through 2019 and describe earlier training rows; they cannot support a claim of
an earlier-origin out-of-sample forecast. Previously inspected evaluation periods
remain exploratory. The build verifies matching baseline/context eligibility,
monthly/neural labels, public-date constraints and finite masked numeric tensors.
