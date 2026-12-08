# Report generation preferences

Recorded from the user's request on 3 December 2026. Read this file before
creating or revising project reports, including Markdown, PDF, Word, and other
report formats. These preferences also apply when editing report builders.
The user's instructions for a particular report take precedence.

## Required data and model overview

Include a readable table, graphic, or combination of both that explains the
data-to-output workflow. The reader should be able to understand the following
without inspecting the code:

| Component | What the report should show |
| --- | --- |
| Nature of the data | Sources, observation unit (such as currency-month), frequency, date range, currencies or other entities, sample size, and relevant missingness, exclusions, or transformations. Distinguish the raw dataset from the sample actually used. |
| Features used | Actual predictors or feature groups used by each model, their meaning, transformations, lags or lookback windows, and feature counts. Include missingness flags, identifiers, embeddings, or other added inputs where used. Identify differences between model specifications. |
| Input dimensions | The model-ready shape, with every axis defined. For example, a tabular input has shape `(N, F)` and a sequence input has shape `(N, T, F)`, where `N` is the number of examples, `T` the lookback length, and `F` the input channels. State actual values where available and distinguish raw features from transformed or embedded dimensions. |
| Nature of the output | The predicted or estimated quantity, its definition, units or scale, forecast horizon, and interpretation. For clustering, describe assignments, labels, or other outputs instead of assuming a forecast target. |
| Output dimensions | The output shape and meaning of each axis, including whether horizons, currencies, or targets are predicted jointly or by separate fits. Distinguish model output from an aggregated evaluation statistic. |
| Network or other model architecture | The structure actually used: layers or stages, widths, activations, and relevant sequence, embedding, pooling, or output components. For other models, show their functional form or pipeline and principal structural settings. Explain what is shared across currencies and what is fitted separately when relevant. |

## Presentation defaults

- Place the overview near the data or methods discussion, before results that
  depend on it. A compact report should retain a concise overview.
- Prefer an architecture or pipeline graphic when it makes the flow easier to
  follow: `data → features → model input → model → output`. Label dimensions at
  the relevant stages and define symbols and abbreviations.
- Use a comparison table or separate diagrams when models have materially
  different feature sets, structures, or outputs. A generic neural-network
  illustration should not substitute for the architectures actually evaluated.
- Keep tables, labels, and captions legible in the delivered format. Describe
  the meaning of the data and outputs in plain language alongside notation.

## Evidence and consistency

- Verify feature lists, dimensions, architecture settings, and sample counts
  against the relevant code, configuration, and saved run artifacts. Describe
  the model that produced the reported results.
- Report horizon-, split-, currency-, or specification-specific counts where
  they differ; label any example count as an example rather than a universal
  dataset size.
- Identify planned models separately from fitted models. Mark unavailable
  details as unavailable rather than filling in assumed values.
- Keep this overview consistent with the report's figures, results tables,
  captions, and any companion methods appendix.

## Before delivery

Confirm that the report contains a table or graphic covering the nature of the
data, the features used, input dimensions, the nature and dimensions of the
output, and the architecture of each network or other model discussed. Check
the rendered layout when delivering a formatted document.
