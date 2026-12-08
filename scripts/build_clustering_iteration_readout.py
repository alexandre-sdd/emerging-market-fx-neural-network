"""Build two concise figures and an evidence-linked Markdown iteration report."""

from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fx_forecasting.evaluation.clustering_handoff import sha256
from fx_forecasting.evaluation.adapted_rfe import mature_mask


def main():
    bundle = ROOT / "reports/forecasting/clustering_iteration_2026-11-30"
    manifest = json.loads((bundle / "manifest.json").read_text())
    for section in ("source_sha256", "implementation_sha256"):
        for name, digest in manifest[section].items():
            assert sha256(ROOT / name) == digest, name
    for name, digest in manifest["outputs"].items():
        assert sha256(bundle / name) == digest, name
    aggregate = pd.read_csv(bundle / "aggregate_summary.csv").set_index("model")
    intervals = pd.read_csv(bundle / "paired_differences.csv")
    folds = pd.read_csv(bundle / "fold_summary.csv")
    sensitivities = pd.read_csv(bundle / "sensitivity_aggregate.csv")
    noise = pd.read_csv(bundle / "routing_refit_aggregate.csv")
    stability = pd.read_csv(bundle / "membership_stability.csv")
    selection = json.loads((bundle / "selection_stability.json").read_text())
    assets = ROOT / "docs/reports/assets"
    assets.mkdir(parents=True, exist_ok=True)
    validation = json.loads((assets / "clustering_iteration_validation_2026-11-30.json").read_text())
    passed = validation["passed"]
    assert validation["failures"] == validation["errors"] == 0
    for name, digest in validation["tested_source_sha256"].items():
        assert sha256(ROOT / name) == digest, f"Source changed after validation: {name}"
    dictionary = pd.read_csv(ROOT / "data/processed/forecast_dataset_v2/feature_dictionary.csv")
    coverage = []
    input_bundle = ROOT / manifest["settings"]["input_bundle"]
    for fold in manifest["settings"]["folds"]:
        for stage, cutoff in [("initial", fold["initial_fit_end"]), ("refit", fold["refit_end"]),
                              ("evaluation", fold["refit_end"])]:
            table = pd.read_parquet(input_bundle / f"inputs_{cutoff}.parquet")
            mask = (mature_mask(table, fold["evaluation_end"], after=cutoff) if stage == "evaluation"
                    else mature_mask(table, cutoff))
            for row in dictionary.to_dict("records"):
                observed = np.isfinite(table.loc[mask, row["feature"]])
                coverage.append({"fold": fold["fold"], "stage": stage, "fit_end": cutoff,
                                 **row, "scored_or_training_rows": int(mask.sum()),
                                 "observed_rows": int(observed.sum()), "observed_fraction": float(observed.mean()),
                                 "currencies_with_observations": int(observed.groupby(level="currency").any().sum())})
    coverage_path = assets / "clustering_iteration_feature_coverage.csv"
    pd.DataFrame(coverage).to_csv(coverage_path, index=False)
    blue, green, gray = "#2563A6", "#18836C", "#727B87"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    rows = [("currency_mean", "Simple currency mean"),
            ("J_cluster_pooled_selection", "Same selected 10: grouped"),
            ("I_cluster_rfe10", "Each group selects its own 10"),
            ("G_rfe10", "Same selected 10: pooled"),
            ("H_cluster_all43", "All 43: grouped"),
            ("F_all43", "All 43: pooled"),
            ("zero_change", "No change"),
            ("A_baseline", "Original 10: pooled")]
    fig, ax = plt.subplots(figsize=(9.2, 3.65))
    for i, (model, label) in enumerate(rows):
        value = aggregate.loc[model, "rmse"]
        color = green if model == "currency_mean" else blue if model == "J_cluster_pooled_selection" else gray
        ax.scatter(value, i, s=65, color=color, zorder=3)
        ax.text(value + .004, i, f"{value:.3f}", va="center", color=color, fontweight="bold" if color != gray else "normal")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis(); ax.set_xlim(4.68, 4.85)
    ax.set_xlabel("Mean currency RMSE · lower is better")
    ax.set_title("Shared selection helps; the simple mean still leads", loc="left", weight="bold", pad=12)
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.axvline(aggregate.loc["currency_mean", "rmse"], color=green, alpha=.3, linestyle="--")
    fig.tight_layout()
    primary_png = assets / "clustering_iteration_2026-11-30_primary.png"
    fig.savefig(primary_png, dpi=180, bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.5, 1]})
    for model, label, color in [("B_correlations", "Pooled + correlations", gray),
                                 ("J_cluster_pooled_selection", "Grouped, shared selection", blue)]:
        values = {9: aggregate.loc[model, "rmse"]}
        for window in [6, 12, 18]:
            values[window] = sensitivities.loc[sensitivities.model.eq(model) & sensitivities.sensitivity.eq(f"window_{window}m"), "rmse"].iloc[0]
        axes[0].plot(sorted(values), [values[w] for w in sorted(values)], "o-", color=color, label=label)
    axes[0].axhline(aggregate.loc["currency_mean", "rmse"], color=green, linestyle="--", label="Simple mean")
    axes[0].axvline(9, color=gray, alpha=.25, linestyle=":")
    axes[0].set_xticks([6, 9, 12, 18]); axes[0].set_xlabel("Trailing window (months); 9 is primary")
    axes[0].set_ylabel("Mean currency RMSE")
    axes[0].set_title("Window choice changes the result", loc="left", weight="bold")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right"); axes[0].grid(alpha=.15)
    heat = stability.groupby(["cutoff", "noise_fraction"]).ari.mean().unstack().sort_index()
    im = axes[1].imshow(heat.to_numpy(), vmin=.65, vmax=1, cmap="Blues", aspect="auto")
    axes[1].set_yticks(range(len(heat)), heat.index)
    axes[1].set_xticks([0, 1], ["5% noise", "10% noise"])
    for i in range(len(heat)):
        for j in range(2):
            axes[1].text(j, i, f"{heat.iloc[i, j]:.2f}", ha="center", va="center",
                         color="white" if heat.iloc[i, j] > .87 else "#102B4A", weight="bold")
    axes[1].set_title("Groups move under noise", loc="left", weight="bold")
    axes[1].set_xlabel("Mean agreement over ten seeds\nARI: 1 = identical membership")
    fig.colorbar(im, ax=axes[1], fraction=.045, pad=.04)
    fig.tight_layout()
    robustness_png = assets / "clustering_iteration_2026-11-30_robustness.png"
    fig.savefig(robustness_png, dpi=180, bbox_inches="tight"); plt.close(fig)
    j = "J_cluster_pooled_selection"
    contrast = intervals.loc[intervals.model.eq(j) & intervals.reference.eq("G_rfe10")].iloc[0]
    wins = sum(folds.loc[folds.model.eq(j)].set_index("fold").rmse < folds.loc[folds.model.eq("G_rfe10")].set_index("fold").rmse)
    ranges = noise.groupby("noise_fraction").rmse.agg(["min", "max"])
    delayed = sensitivities.loc[sensitivities.sensitivity.eq("announcement_delay_1m"), "rmse"].iloc[0]
    eighteen = sensitivities.loc[sensitivities.sensitivity.eq("window_18m") & sensitivities.model.eq(j)].iloc[0]
    report = f'''# Clustering: what the new checks show

30 November 2026 · Three-month forecasts · 39 currencies · 4,172 matched observations

**Result:** fitting groups with a shared selected feature list lowers RMSE from
{aggregate.loc['G_rfe10', 'rmse']:.3f} to **{aggregate.loc[j, 'rmse']:.3f}**. It still trails the simple currency-mean forecast
(**{aggregate.loc['currency_mean', 'rmse']:.3f}**). The primary result does not establish a forecasting advantage over that benchmark.

![Matched primary forecast errors](assets/{primary_png.name})

## What changed—and what we can attribute to it

The earlier comparison mixed two choices: fitting a model for each group and
letting each group select its own predictors. We added one model: **use the same
ten predictors selected for the pooled model, then fit separate group models**.
The feature lists are recovered independently at each historical fit date.
Group-specific scaling and separately tuned penalties remain part of this procedure.

The new model improves on pooled selection in **{wins}/3 periods**. Its aggregate
RMSE difference is {contrast.rmse_difference:+.3f}; the conditional 95% time-block
interval is [{contrast.conditional_block_low:+.3f}, {contrast.conditional_block_high:+.3f}], including zero.
With all 43 predictor types, grouped and pooled RMSE are nearly identical
({aggregate.loc['H_cluster_all43', 'rmse']:.3f} versus {aggregate.loc['F_all43', 'rmse']:.3f}). Selecting a different ten for each
group scores {aggregate.loc['I_cluster_rfe10', 'rmse']:.3f}, worse than sharing the selected list. More local selection has not helped here.

## Stability: predictions can be steady while explanations move

![Window sensitivity and group stability](assets/{robustness_png.name})

| Check | Observed result | Meaning |
| --- | --- | --- |
| Rebuild groups and refit Ridge, ten seeds | RMSE {ranges.loc[.05, 'min']:.3f}–{ranges.loc[.05, 'max']:.3f} at 5% noise; {ranges.loc[.1, 'min']:.3f}–{ranges.loc[.1, 'max']:.3f} at 10% | Forecast errors stay close to the clean fit. |
| Refit group memberships, four cutoffs | Mean ARI {stability.groupby(['cutoff', 'noise_fraction']).ari.mean().min():.2f}–{stability.groupby(['cutoff', 'noise_fraction']).ari.mean().max():.2f}; worst seed {stability.ari.min():.2f} | Some group assignments change; groups are not fixed economic truths. |
| Rerun full 43-to-10 selection at the first development refit | Both 10% noise seeds retain 8/10 predictors; Jaccard {selection[0]['jaccard']:.2f} | Similar errors do not establish a unique feature explanation. Two seeds are a limited diagnostic. |
| Delay announcement availability by one month | RMSE {delayed:.3f}, versus 4.822 without extra delay | Policy additions still fail to improve this comparison. |

The 18-month sensitivity scores **{eighteen.rmse:.3f}**, below the mean benchmark's
{aggregate.loc['currency_mean', 'rmse']:.3f}; its MAE remains worse ({eighteen.mae:.3f} versus {aggregate.loc['currency_mean', 'mae']:.3f}).
This is a candidate for a future fixed test, not a replacement for the primary
nine-month specification after inspecting results. All 6/12/18-month outcomes are exported.

Routing refits keep the saved feature lists, rebuild peer context, and retune
Ridge after training-input noise. The two selection refits hold the clean
memberships and penalty fixed. These are **separate component checks**, not a
complete joint RFE-pipeline simulation or coherent primitive-data simulation.

## What this supports next

Keep the simple mean as the primary benchmark and retain shared selection plus
group fitting as the strongest learned candidate in the matched primary table.
Record the longer-window candidate before collecting genuinely unseen outcomes;
do not use these results to justify a neural-model search.

The client literature supplies the rationale: interactions and shrinkage
([Filippou et al., 2021](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf)),
strong simple benchmarks and currency-specific evaluation
([Cheung et al., 2019](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf)),
and careful forecast-comparison inference
([Clark–West, 2007](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf)).
This remains an adaptation using revised data and previously inspected periods.
Six-month paired block intervals condition on fitted models; no automatic
Clark–West significance or carry-trade profitability is claimed.

**Verification:** {passed} relevant tests passed; optional DTW was deselected.
Both prior bundles, four clean partitions, correlation flags, and announcement
encodings were verified. Prior pooled-selection and announcement forecasts
reproduce within 1e-10. No new data was downloaded. See the
[independent review](clustering_iteration_review_2026-11-30.md),
[feature audit](../data/feature_iteration_audit_2026-11-30.md),
[frozen specification](../../config/clustering_iteration.json),
[full results](../../reports/forecasting/clustering_iteration_2026-11-30/aggregate_summary.csv)
and [run instructions](clustering_iteration_reproduction.md).
'''
    destination = ROOT / "docs/reports/clustering_iteration_2026-11-30.md"
    destination.write_text(report)
    evidence = {"experiment_manifest": str((bundle / "manifest.json").relative_to(ROOT)),
                "manifest_sha256": sha256(bundle / "manifest.json"),
                "report_sha256": sha256(destination), "focused_tests_passed": passed,
                "optional_dtw_deselected": True,
                "primary_rmse": aggregate.rmse.to_dict(),
                "figures": {str(p.relative_to(ROOT)): sha256(p) for p in [primary_png, robustness_png]},
                "feature_coverage_sha256": sha256(coverage_path),
                "builder_sha256": sha256(Path(__file__).resolve())}
    (assets / "clustering_iteration_2026-11-30_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Report and two figures saved; {passed} tests; verified all result hashes.")


if __name__ == "__main__":
    main()
