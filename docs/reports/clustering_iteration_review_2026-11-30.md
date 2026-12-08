# Independent review of the November 30 clustering iteration

The saved experiment supports an exploratory comparison of grouped and pooled Ridge with matched feature lists. I verified the recorded input, implementation, and output hashes, including the source and output hashes in both reused bundles. I checked saved records and predictions without rerunning models.

## Timing and scoring

- Training and tuning require mature three-month targets. Each tuning and evaluation block starts after its preceding fit cutoff. Evaluation origins run January 2017–September 2019, January 2020–September 2022, and January 2023–May 2026. The rolling correlations use trailing origin-month returns. Memberships and regime thresholds fit through their applicable cutoffs. Release-time validity remains subject to the revised data and retrospective sample masks.
- The primary models, window and announcement sensitivities, and all twenty routing refits share 4,172 unique currency-month observations across 39 currencies. MAD in May 2026 is the sole gap in the 107-month scoring grid. Both selection refits match the 1,287 fold-one keys and targets exactly.
- All 72 grouped J records use the ten saved G feature types for their respective initial and refit dates. J scores 4.7373 versus G at 4.7651, I at 4.7587, and the currency mean at 4.7074 on equal-currency RMSE. J and G compare grouping at matched features with group-specific preprocessing and independently tuned penalties. Their fold-three penalties are 1.0 and 0.1, respectively. H and F differ by only −0.0001 RMSE.

## Scope of the robustness evidence

- The 18-month sensitivity improves on the currency mean in RMSE (4.6914 versus 4.7074) and trails it in MAE (3.5207 versus 3.5138). The nine-month specification remains the primary result.
- Routing refits regenerate cutoff-specific memberships, peer correlations and flags, jitter observed continuous training features, and retune and refit Ridge with the saved RFE lists. Tuning and evaluation carry the regenerated descriptors and receive zero additive feature jitter. The resulting J spans 4.7347–4.7406 at 5% noise and 4.7336–4.7440 at 10%. The separate two-seed selection diagnostic reruns pooled forest RFE and Ridge for fold one, holding its prior penalty and clean descriptors fixed. Both seeds retain eight of the original ten feature types. These are component diagnostics.
- The bootstrap jointly resamples squared forecast errors across currencies and models in six-month moving blocks within each fold. This retains local dependence from overlapping horizons within each block. The intervals are conditional on the saved fits, omit cross-fold and longer-horizon dependence beyond block length, and all include zero. J minus G is −0.0278 with a conditional interval of [−0.0762, 0.0231].

## Reproducibility notes

The runner now passes the configured `fit_start`, `correlation_window`, and announcement `recent_months` explicitly and rejects a forecast horizon that differs from the cached targets. The recorded rerun reproduced all 20 non-manifest outputs byte for byte, and I verified the updated manifest hashes. Announcement state channels respect the later of the lagged public month and effective month. Public age and recency channels begin at the lagged public month. [Validation record](assets/clustering_iteration_validation_2026-11-30.json)
