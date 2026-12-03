# Incremental experiment ledger

Specification frozen in `config/clustering_iteration.json` before new scoring.
This run uses previous snapshots only. Both prior bundles' output hashes were
checked before implementation. Remote main remains at `1fc382b` after fetching.

| Question | Reused evidence | New computation |
| --- | --- | --- |
| Does grouping alone help with all 43 types? | F/H forecasts, 17 November | Direct paired contrast and conditional intervals |
| Is improvement due to grouping or group-specific selection? | G/I feature lists, fits and forecasts | Grouped Ridge with exactly G's dated feature lists |
| Do the memberships survive noise? | Four clean dated input/membership snapshots | 5%/10%, ten seeds, all four cutoffs; ARI/coassignment |
| Does the routed procedure survive refitting? | Saved pooled selections and original split rules | Recluster/rebuild peer context; noisy training features; retune and refit Ridge |
| Does selection itself survive noise? | Saved pooled RFE and forest specification | Two 10% refits at the first development refit only |
| Does the result depend on nine months or same-month disclosures? | Existing multi-window pairs and announcement registry | Fixed 6/12/18-month sensitivities and +1-month effect-aware public delay |

Routing refits retain saved pooled RFE lists. Selection refits are a separate
two-seed component check. Neither is labeled a full joint RFE-pipeline simulation.
No alternate window or noisy variant may replace the primary nine-month result.

## Completed outcomes

| Comparison or check | Result |
| --- | --- |
| Grouped minus pooled, all 43 | -0.00011 RMSE; conditional interval [-0.02757, 0.03515] |
| Grouped shared selection versus pooled selection | 4.73728 versus 4.76511; improves all three fold point estimates; interval for difference [-0.07620, 0.02312] |
| Group-specific selection versus shared selection in grouped models | 4.75868 versus 4.73728; additional local selection does not improve aggregate error |
| Strongest simple primary control | Currency training mean 4.70737, lower than the new model's 4.73728 |
| 18-month sensitivity | Grouped shared selection 4.69137 RMSE, below the mean; MAE 3.52073 is above mean's 3.51378. Remains a sensitivity, not a promoted primary model |
| Routing refits | 5% noise RMSE 4.73471–4.74061; 10% 4.73364–4.74400 |
| Membership refits | 80 partitions; cutoff/scale mean ARI 0.843–0.977; lowest seed 0.656 |
| Two selection refits | Each retains 8/10 types, Jaccard 0.667; clean held-out RMSE 4.21956/4.22374 versus clean pooled 4.24085 in fold one |
| Extra announcement month | 4.82488 versus 4.82195; no improvement |

All paired primary intervals include zero. No neural model or additional search
was started. These historical results remain exploratory.

## Validation and review

- 38 relevant tests passed; optional DTW integration was deselected.
- Both previous bundles verified; four dated partitions and their flags and
  announcement features replay; pooled-selection and announcement forecasts
  agree within 1e-10. New comparisons use identical observed targets.
- Independent review identified implicit helper defaults. Configuration fields
  now pass explicitly, and unsupported horizon changes fail visibly. A final
  rerun produced all 20 result files byte-for-byte identically. The reviewer
  verified the final source, implementation and output hashes.
- The 53 starting files were backed up. Apart from intentional README/checklist
  updates, all 51 other starting files—including both user-edited notebooks—are
  unchanged. No push, merge, new input download or original-environment edit.

Status: completed. The [short report](clustering_iteration_2026-11-30.md),
[review](clustering_iteration_review_2026-11-30.md), and
[reproduction instructions](clustering_iteration_reproduction.md) are ready.
Joint selection/routing stress and truly unseen outcomes remain future work,
not omitted computations from this bounded specification.
