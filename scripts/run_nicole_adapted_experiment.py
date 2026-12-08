"""Adapt Nicole's RFE/cluster comparison to local policy features, with dated fits."""

from pathlib import Path
import sys
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from fx_forecasting.data.panel import build_feature_panel, LOCAL_FEATURES, GLOBAL_FEATURES
from fx_forecasting.data.forecast_dataset import assemble_forecast_panel
from fx_forecasting.evaluation.grouping_screen import make_screen_panel
from fx_forecasting.evaluation.context_screen import BASE_FEATURES, CORRELATION_FEATURES, POLICY_FEATURES
from fx_forecasting.evaluation.adapted_rfe import (
    fit_candidates, predict_groups, metrics, mature_mask, perturb_inputs,
)
from fx_forecasting.models.currency_clustering import compare_clusterings
from fx_forecasting.evaluation.clustering_handoff import sha256

CONFIG = ROOT/"config/nicole_adapted_experiment.json"
OUTPUT = ROOT/"reports/forecasting/nicole_adapted_2026-11-17"


def make_tables(panel, observations, settings, registry, cutoffs, output):
    cache, members = {}, {}
    target = make_screen_panel(panel.fx, (3,))["target_3m"]
    for cutoff in sorted(cutoffs):
        print(f"Rebuilding memberships and feature thresholds through {cutoff}", flush=True)
        comparison = compare_clusterings(panel.fx, fit_start=settings["fit_start"], fit_end=cutoff,
                                         k_values=(3,), bootstrap_reps=0, seed=settings["seed"], include_dtw=False)
        m = comparison.memberships.loc[comparison.memberships.method.eq("adjusted_average")].copy()
        s = {**settings, "fit_end": cutoff}
        assembled = assemble_forecast_panel(panel, observations, m, registry, s)
        p = assembled.expanded if hasattr(assembled, "expanded") else assembled.panel
        table = p.local.copy()
        periods = table.index.get_level_values("period")
        for column in p.global_features:
            table[column] = p.global_features[column].reindex(periods).to_numpy()
        for feature, family in (("rate_diff", "policy"), ("inflation_diff", "inflation")):
            table[f"{feature}_carried"] = p.provenance[[f"{family}_carried_domestic", f"{family}_carried_us"]].any(axis=1).astype(float)
        table["target"] = target.reindex(table.index)
        table["target_endpoint"] = periods+3
        required = [f for f in LOCAL_FEATURES if f not in ("rate_diff", "inflation_diff")] + list(GLOBAL_FEATURES)
        table["eligible_input"] = np.isfinite(table[required]).all(axis=1)
        cache[cutoff] = table
        members[cutoff] = m.set_index("currency").cluster.astype(int).to_dict()
        m.to_csv(output/f"memberships_{cutoff}.csv", index=False)
        assembled.thresholds.to_csv(output/f"thresholds_{cutoff}.csv", index=False)
        table.to_parquet(output/f"inputs_{cutoff}.parquet")
    return cache, members


def paired_intervals(predictions, settings):
    """Paired six-month moving-block resampling, synchronized across currencies."""
    models = sorted(predictions.model.unique())
    rng = np.random.default_rng(settings["seed"])
    fold_data = []
    for fold, frame in predictions.groupby("fold"):
        squared = frame.assign(error=(frame.actual-frame.prediction)**2).pivot(index=["origin", "currency"], columns="model", values="error")
        months = sorted(frame.origin.unique()); currencies = sorted(frame.currency.unique())
        a = squared.reindex(pd.MultiIndex.from_product([months, currencies], names=["origin", "currency"]))[models].to_numpy().reshape(len(months), len(currencies), len(models))
        fold_data.append(a)
    all_rows = np.concatenate(fold_data)
    observed = np.sqrt(np.nanmean(all_rows, axis=0)).mean(axis=0)
    boot = []
    for _ in range(settings["reps"]):
        draws = []
        for a in fold_data:
            n = len(a); block = settings["block_months"]
            starts = rng.integers(0, max(1, n-block+1), size=int(np.ceil(n/block)))
            ix = np.concatenate([np.arange(s, min(n, s+block)) for s in starts])[:n]
            draws.append(a[ix])
        boot.append(np.sqrt(np.nanmean(np.concatenate(draws), axis=0)).mean(axis=0))
    boot = np.array(boot); records = []
    for reference in ("A_baseline", "zero_change"):
        j = models.index(reference)
        for i, model in enumerate(models):
            low, high = np.quantile(boot[:, i]-boot[:, j], [.025, .975])
            records.append({"model": model, "reference": reference, "rmse_difference": observed[i]-observed[j],
                            "paired_block_low": low, "paired_block_high": high})
    return pd.DataFrame(records)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    settings = json.loads((ROOT/"config/forecast_dataset_v2.json").read_text())
    registry = json.loads((ROOT/"config/currency_policy_events.json").read_text())
    obs_path = ROOT/"data/ingested/observations.parquet"
    observations = pd.read_parquet(obs_path)
    panel = build_feature_panel(observations=observations)
    cutoffs = {f[k] for f in config["folds"] for k in ("initial_fit_end", "refit_end")}
    tables, memberships = make_tables(panel, observations, settings, registry, cutoffs, OUTPUT)
    v2 = json.loads((ROOT/"data/processed/forecast_dataset_v2/dataset_metadata.json").read_text())
    features = tuple(v2["local_features"]+v2["global_features"])
    assert len(features) == 43 and not any("irr" in f for f in features)
    baseline = (*LOCAL_FEATURES, *GLOBAL_FEATURES)
    specs = {
        "A_baseline": (baseline, False, False),
        "B_correlations": ((*baseline, *CORRELATION_FEATURES), False, False),
        "C_policy_changes": ((*baseline, *POLICY_FEATURES), False, False),
        "D_corr_policy": ((*baseline, *CORRELATION_FEATURES, *POLICY_FEATURES), False, False),
        "E_neer": ((*baseline, "neer_change_1m"), False, False),
        "F_all43": (features, False, False),
        "G_rfe10": (features, True, False),
        "H_cluster_all43": (features, False, True),
        "I_cluster_rfe10": (features, True, True),
        "own_fx_ridge": (tuple(LOCAL_FEATURES[:4]), False, False),
    }
    dictionary = pd.read_csv(ROOT/"data/processed/forecast_dataset_v2/feature_dictionary.csv")
    continuous = set(dictionary.loc[~dictionary.units.eq("indicator"), "feature"])
    continuous -= {f for f in features if f.endswith(("_high", "_low"))}
    all_predictions, grids, metadata, noise, selected = [], [], [], [], []
    development_choice = None
    for fold in config["folds"]:
        number = fold["fold"]
        if number == 3:
            dev, _ = metrics(pd.concat(all_predictions, ignore_index=True))
            ranked = dev.groupby("model").rmse.mean().sort_values()
            development_choice = {"rule": "Lowest mean fold-1/2 equal-currency RMSE, including controls", "model": ranked.index[0], "scores": ranked.to_dict()}
            (OUTPUT/"development_choice.json").write_text(json.dumps(development_choice, indent=2)+"\n")
        initial, final = tables[fold["initial_fit_end"]], tables[fold["refit_end"]]
        training = mature_mask(initial, fold["initial_fit_end"])
        tuning = mature_mask(initial, fold["refit_end"], after=fold["initial_fit_end"])
        refit = mature_mask(final, fold["refit_end"])
        evaluation = mature_mask(final, fold["evaluation_end"], after=fold["refit_end"])
        scored = final.loc[evaluation]
        if not training.any() or not tuning.any() or not evaluation.any():
            raise ValueError("Infeasible predeclared fold")
        counts = {"fold": number, "train": int(training.sum()), "tuning": int(tuning.sum()), "refit": int(refit.sum()), "evaluation": int(evaluation.sum())}
        print(counts, flush=True)
        def forecast_frame(name, pred):
            return pd.DataFrame({"fold": number, "model": name, "origin": scored.index.get_level_values("period").astype(str),
                                 "currency": scored.index.get_level_values("currency"), "actual": scored.target.to_numpy(), "prediction": pred})
        for name, (columns, use_rfe, clustered) in specs.items():
            print(f"Fold {number}: {name}", flush=True)
            initial_map = memberships[fold["initial_fit_end"]] if clustered else {c: 0 for c in panel.fx.columns}
            final_map = memberships[fold["refit_end"]] if clustered else {c: 0 for c in panel.fx.columns}
            candidates, records = fit_candidates(initial, training, columns, initial_map, config["l2_grid"],
                                                 select=use_rfe, keep=config["rfe_keep"], forest=config["forest"])
            scores = []
            for penalty, fitted in candidates.items():
                pred = predict_groups(fitted, initial.loc[tuning], initial_map)
                errors = pd.Series((initial.loc[tuning].target.to_numpy()-pred)**2, index=initial.loc[tuning].index.get_level_values("currency"))
                score = float(errors.groupby(level=0).mean().pow(.5).mean())
                grids.append({"fold": number, "model": name, "penalty": penalty, "tuning_rmse": score})
                scores.append((score, penalty))
            _, penalty = min(scores)
            fits, final_records = fit_candidates(final, refit, columns, final_map, [penalty],
                                                select=use_rfe, keep=config["rfe_keep"], forest=config["forest"])
            fitted = fits[penalty]
            predicted = predict_groups(fitted, scored, final_map)
            all_predictions.append(forecast_frame(name, predicted))
            for stage, stage_records in (("initial", records), ("refit", final_records)):
                metadata.append({"fold": number, "model": name, "stage": stage, "fit_end": fold["initial_fit_end"] if stage == "initial" else fold["refit_end"],
                                 "selected_penalty": penalty, "groups": stage_records})
                for record in stage_records:
                    for feature in record["selected_features"]:
                        selected.append({"fold": number, "model": name, "stage": stage, "group": record["group"], "feature": feature})
            if name in ("A_baseline", "F_all43", "G_rfe10"):
                for fraction in config["noise_scales"]:
                    for seed in config["noise_seeds"]:
                        perturbed = perturb_inputs(scored, fitted[0], fraction, seed, set(v2["global_features"]), continuous)
                        pred = predict_groups(fitted, perturbed, final_map)
                        f = forecast_frame(name, pred); f["noise_scale"] = fraction; f["seed"] = seed
                        noise.append(f)
            pd.concat(all_predictions, ignore_index=True).to_parquet(OUTPUT/"predictions.partial.parquet", index=False)
        all_predictions.append(forecast_frame("zero_change", np.zeros(len(scored))))
        means = final.loc[refit].groupby(level="currency").target.mean()
        all_predictions.append(forecast_frame("currency_mean", scored.index.get_level_values("currency").map(means).to_numpy()))
        summary, _ = metrics(pd.concat(all_predictions, ignore_index=True))
        print(summary.loc[summary.fold.eq(number)].to_string(index=False), flush=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    assert predictions.groupby("model").size().nunique() == 1
    for _, frame in predictions.groupby("fold"):
        reference = frame.loc[frame.model.eq("A_baseline"), ["origin", "currency", "actual"]].reset_index(drop=True)
        for _, part in frame.groupby("model"):
            pd.testing.assert_frame_equal(reference, part[["origin", "currency", "actual"]].reset_index(drop=True))
    summary, currency = metrics(predictions)
    aggregate, _ = metrics(predictions, ("model",))
    noisy = pd.concat(noise, ignore_index=True)
    noise_summary, _ = metrics(noisy, ("fold", "model", "noise_scale", "seed"))
    noise_aggregate, _ = metrics(noisy, ("model", "noise_scale", "seed"))
    for name, frame in (("fold_summary.csv", summary), ("aggregate_summary.csv", aggregate), ("currency_metrics.csv", currency),
                        ("tuning_grid.csv", pd.DataFrame(grids)), ("selected_features.csv", pd.DataFrame(selected)),
                        ("noise_summary.csv", noise_summary), ("noise_aggregate.csv", noise_aggregate),
                        ("paired_block_intervals.csv", paired_intervals(predictions, config["uncertainty"]))):
        frame.to_csv(OUTPUT/name, index=False)
    predictions.to_parquet(OUTPUT/"predictions.parquet", index=False)
    (OUTPUT/"predictions.partial.parquet").unlink(missing_ok=True)
    (OUTPUT/"fitted_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    (OUTPUT/"settings.json").write_text(json.dumps(config, indent=2)+"\n")
    implementation = [Path(__file__), ROOT/"src/fx_forecasting/evaluation/adapted_rfe.py", ROOT/"src/fx_forecasting/data/forecast_dataset.py", ROOT/"src/fx_forecasting/data/panel.py", ROOT/"src/fx_forecasting/data/currency_context.py", ROOT/"src/fx_forecasting/models/currency_clustering.py"]
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "config": config, "development_choice": development_choice,
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [obs_path, CONFIG, ROOT/"config/research_sample.json", ROOT/"config/forecast_dataset_v2.json", ROOT/"config/currency_policy_events.json"]},
                "implementation_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in implementation},
                "outputs": {p.name: sha256(p) for p in sorted(OUTPUT.iterdir()) if p.is_file() and p.name != "manifest.json"},
                "checks": {"identical_scored_rows_and_actuals": True, "original_unclipped_targets": True, "past_fitted_groups_and_preprocessing": True,
                           "no_retrospective_IRR_predictors": True, "candidate_types": len(features)}}
    (OUTPUT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("ALL FOLDS COMPLETE\n"+aggregate.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
