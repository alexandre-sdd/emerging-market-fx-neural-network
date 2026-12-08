# Interactions and timing: protocol

**Written:** 1 December 2026, before the interaction inputs or the no-lag
inputs were built and before any forecast of these tests was computed.

Both tests use the wide Ridge penalty grid (1e-4 … 1e2) for every model,
because the null diagnostics showed the original grid binds.

## (c) Interactions: can a common input act differently across currencies?

A US input that is the same for all currencies can only shift every forecast
the same way. Each block is therefore added together with its interactions:

| Block | Inputs added |
| --- | --- |
| Fed stance | `fed_taylor_gap`, × EMDE indicator, × `rate_diff`, × `follow_beta` |
| Party control | the six party inputs, each × EMDE indicator |
| Uncertainty | the three indices, each × EMDE indicator and × `rate_diff` |

EMDE = IMF emerging-and-developing group of `config/research_sample.json`.
Interactions use the raw inputs; the screen's preprocessing then scales them.

**Decision rule (per block, 3 months, 34 currencies outside ARS, TRY, BRL,
RON, RSD):** useful only if (1) 2010–2026: R² change > 0 and one-sided
Clark–West p < 0.05 after Holm correction over the 3 blocks, and (2)
2004–2009 (credit-off baseline, 24-month validation): R² change > 0.

## (d) Timing: is the lag hiding the effect?

Diagnostic upper bound only, not a usable forecast: the same blocks without
any publication lag (policy rates and uncertainty indices of month t, US
inflation of month t; follow-the-Fed inputs from month t). If even this
version shows no gain, the lag is not what hides the effect. Reported at 1
and 3 months, 2010–2026, 34 currencies; no decision rule.
