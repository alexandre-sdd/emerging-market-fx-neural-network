"""Incremental, matched-feature routing and component-refit diagnostics."""

from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from fx_forecasting.data.panel import LOCAL_FEATURES, GLOBAL_FEATURES
from fx_forecasting.evaluation.adapted_rfe import fit_candidates, predict_groups, mature_mask, metrics
from fx_forecasting.evaluation.clustering_handoff import sha256
from fx_forecasting.evaluation.iteration_stability import (
    fit_return_groups, replace_correlations, replace_announcements, perturb_training,
)
from fx_forecasting.evaluation.literature_screen import equal_currency_rmse
from run_literature_quick_win import bootstrap_differences

CONFIG = ROOT / "config/clustering_iteration.json"


def validate_bundle(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Changed cached output: {folder / name}")
    for name, digest in manifest.get("source_sha256", {}).items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Changed cached source: {name}")
    return manifest


def forecast_frame(table, mask, fold, name, prediction):
    scored = table.loc[mask]
    return pd.DataFrame({"fold": fold, "model": name,
                         "origin": scored.index.get_level_values("period").astype(str),
                         "currency": scored.index.get_level_values("currency"),
                         "actual": scored.target.to_numpy(), "prediction": prediction})


def export_fit(fits, records):
    result = []
    for record in records:
        model = fits[record["group"]]
        d = model.design
        labels = [*d.features, *(f + "__missing" for f in d.features),
                  *("currency_" + c for c in d.currencies),
                  "rate_diff_carried", "inflation_diff_carried"]
        selected_labels = [labels[i] for i in d.columns(model.selected)]
        result.append({**record, "intercept": float(model.ridge.intercept_),
                       "coefficients": dict(zip(selected_labels, map(float, model.ridge.coef_)))})
    return result


def fit_fold(initial, final, fold, initial_members, final_members,
             initial_features, final_features, penalties, name, *, initial_training=None, final_training=None):
    """Optional noisy training tables leave tuning/evaluation descriptors separate."""
    train = mature_mask(initial, fold["initial_fit_end"])
    tune = mature_mask(initial, fold["refit_end"], after=fold["initial_fit_end"])
    refit = mature_mask(final, fold["refit_end"])
    evaluate = mature_mask(final, fold["evaluation_end"], after=fold["refit_end"])
    if not all(mask.any() for mask in (train, tune, refit, evaluate)):
        raise ValueError("Infeasible frozen fold")
    initial_training = initial if initial_training is None else initial_training
    final_training = final if final_training is None else final_training
    candidates, records = fit_candidates(initial_training, train, initial_features, initial_members, penalties)
    choices, grid = [], []
    for penalty, fits in candidates.items():
        value = equal_currency_rmse(initial.loc[tune], predict_groups(fits, initial.loc[tune], initial_members))
        choices.append((value, penalty))
        grid.append({"fold": fold["fold"], "model": name, "penalty": penalty, "tuning_rmse": value})
    _, penalty = min(choices)
    fitted, final_records = fit_candidates(final_training, refit, final_features, final_members, [penalty])
    prediction = predict_groups(fitted[penalty], final.loc[evaluate], final_members)
    meta = {"fold": fold["fold"], "model": name, "penalty": penalty,
            "initial_fit_end": fold["initial_fit_end"], "refit_end": fold["refit_end"],
            "initial_features": list(initial_features), "refit_features": list(final_features),
            "initial_memberships": initial_members, "refit_memberships": final_members,
            "initial_groups": export_fit(candidates[penalty], records),
            "refit_groups": export_fit(fitted[penalty], final_records)}
    for key, cutoff in [("initial_groups", fold["initial_fit_end"]), ("refit_groups", fold["refit_end"])]:
        assert all(pd.Period(r["training_last_endpoint"], "M") <= pd.Period(cutoff, "M") for r in meta[key])
    return forecast_frame(final, evaluate, fold["fold"], name, prediction), grid, meta


def assert_matched(predictions, reference="A_baseline"):
    for _, group in predictions.groupby("fold"):
        keys = group.loc[group.model.eq(reference), ["origin", "currency", "actual"]].reset_index(drop=True)
        for _, frame in group.groupby("model"):
            pd.testing.assert_frame_equal(keys, frame[["origin", "currency", "actual"]].reset_index(drop=True))


def main():
    started = time.monotonic()
    config = json.loads(CONFIG.read_text())
    output = ROOT / config["output_bundle"]
    output.mkdir(parents=True, exist_ok=True)
    base, announcement_dir = ROOT / config["input_bundle"], ROOT / config["announcement_bundle"]
    validate_bundle(base)
    validate_bundle(announcement_dir)
    old_config = json.loads((base / "settings.json").read_text())
    if config["horizon"] != old_config["horizon"]:
        raise ValueError("Cached targets cannot implement a different forecast horizon")
    settings = json.loads((ROOT / "config/forecast_dataset_v2.json").read_text())
    registry = json.loads((ROOT / "config/currency_policy_events.json").read_text())
    dictionary = pd.read_csv(ROOT / "data/processed/forecast_dataset_v2/feature_dictionary.csv")
    features = tuple(dictionary.feature)
    assert len(features) == 43
    continuous = set(dictionary.loc[dictionary.block.isin(config["refit_noise"]["continuous_blocks"]), "feature"])
    global_features = set(dictionary.loc[dictionary.scope.eq("global"), "feature"])
    pair_path = ROOT / config["pair_cache"]
    pairs = pd.read_parquet(pair_path)
    pairs = pairs.loc[pairs.return_view.eq("raw") & pairs.window.isin([6, 9, 12, 18])].copy()
    old_predictions = pd.read_parquet(base / "predictions.parquet")
    announcements_pred = pd.read_parquet(announcement_dir / "predictions.parquet")
    old_metadata = json.loads((base / "fitted_metadata.json").read_text())
    selections = {}
    for record in old_metadata:
        if record["model"] == "G_rfe10":
            selected = tuple(record["groups"][0]["selected_features"])
            if record["fit_end"] in selections:
                assert selections[record["fit_end"]] == selected
            selections[record["fit_end"]] = selected
    cutoffs = sorted(selections)
    tables, members, clean_checks = {}, {}, []
    for cutoff in cutoffs:
        tables[cutoff] = pd.read_parquet(base / f"inputs_{cutoff}.parquet")
        m = pd.read_csv(base / f"memberships_{cutoff}.csv")
        members[cutoff] = dict(zip(m.currency, m.cluster.astype(int)))
        assert fit_return_groups(tables[cutoff], cutoff, fit_start=config["fit_start"], k=config["peer_k"]) == members[cutoff]
        rebuilt, _ = replace_correlations(tables[cutoff], pairs, members[cutoff], cutoff,
                                           window=config["correlation_window"])
        corr = [f for f in rebuilt if f.startswith("corr_")]
        np.testing.assert_allclose(rebuilt[corr], tables[cutoff][corr], rtol=0, atol=1e-12, equal_nan=True)
        replay = replace_announcements(tables[cutoff], registry, settings, delay=0,
                                        recent=config["announcement_sensitivity"]["recent_months"])
        names = dictionary.loc[dictionary.block.eq("arrangement"), "feature"].tolist()
        pd.testing.assert_frame_equal(replay[names], tables[cutoff][names])
        clean_checks.append({"cutoff": cutoff, "memberships_exact": True,
                             "correlations_flags_replay_1e_12": True, "announcements_exact": True})
    print("VERIFIED: prior bundles, four partitions, correlations/flags and announcement replay", flush=True)
    predictions = [old_predictions.loc[old_predictions.model.isin(config["cached_models"])].copy()]
    grids, metadata, sensitivity, coverage = [], [], [], []
    for fold in config["folds"]:
        a, b = fold["initial_fit_end"], fold["refit_end"]
        initial, final = tables[a], tables[b]
        pred, grid, meta = fit_fold(initial, final, fold, members[a], members[b],
                                    selections[a], selections[b], config["l2_grid"], config["primary_new_model"])
        predictions.append(pred); grids.extend(grid); metadata.append(meta)
        # Reconstruct the prior pooled selected model without rerunning its forest.
        pooled = {c: 0 for c in members[b]}
        prior = next(r for r in old_metadata if r["fold"] == fold["fold"] and r["model"] == "G_rfe10" and r["stage"] == "refit")
        mask = mature_mask(final, b)
        fit, _ = fit_candidates(final, mask, selections[b], pooled, [prior["selected_penalty"]])
        evaluate = mature_mask(final, fold["evaluation_end"], after=b)
        previous = old_predictions.loc[old_predictions.fold.eq(fold["fold"]) & old_predictions.model.eq("G_rfe10")]
        np.testing.assert_allclose(predict_groups(fit[prior["selected_penalty"]], final.loc[evaluate], pooled), previous.prediction, rtol=0, atol=1e-10)
        print(f"PRIMARY fold {fold['fold']}: matched routing model RMSE {equal_currency_rmse(final.loc[evaluate], pred.prediction):.5f}", flush=True)
    primary = pd.concat(predictions, ignore_index=True)
    assert_matched(primary)
    primary.to_parquet(output / "predictions.parquet", index=False)
    summary, currency = metrics(primary)
    aggregate, pooled_currency = metrics(primary, ("model",))
    intervals = bootstrap_differences(primary, config["primary_pairs"], config["uncertainty"])
    for name, table in [("fold_summary.csv", summary), ("aggregate_summary.csv", aggregate),
                        ("currency_metrics.csv", currency), ("currency_aggregate.csv", pooled_currency),
                        ("paired_differences.csv", intervals)]:
        table.to_csv(output / name, index=False)
    # Each window changes the descriptors, not the clean selected feature lists.
    for window in config["window_sensitivity"]["windows"]:
        altered = {c: replace_correlations(tables[c], pairs, members[c], c, window=window)[0] for c in cutoffs}
        for fold in config["folds"]:
            a, b = fold["initial_fit_end"], fold["refit_end"]
            for name in config["window_sensitivity"]["models"]:
                grouped = name == config["primary_new_model"]
                columns_a = selections[a] if grouped else (*LOCAL_FEATURES, *GLOBAL_FEATURES, "corr_eur", "corr_cny", "corr_peers")
                columns_b = selections[b] if grouped else columns_a
                p, grid, meta = fit_fold(altered[a], altered[b], fold,
                                        members[a] if grouped else {c: 0 for c in members[a]},
                                        members[b] if grouped else {c: 0 for c in members[b]},
                                        columns_a, columns_b, config["l2_grid"], name)
                p["sensitivity"] = f"window_{window}m"; sensitivity.append(p)
                grids.extend({**r, "sensitivity": f"window_{window}m"} for r in grid)
                metadata.append({**meta, "sensitivity": f"window_{window}m"})
                e = mature_mask(altered[b], fold["evaluation_end"], after=b)
                for feature in ("corr_eur", "corr_cny", "corr_peers"):
                    coverage.append({"fold": fold["fold"], "window": window, "feature": feature,
                                     "observed_fraction": float(altered[b].loc[e, feature].notna().mean())})
        print(f"WINDOW {window}: complete", flush=True)
    announcement_features = (*LOCAL_FEATURES, *GLOBAL_FEATURES,
                             *dictionary.loc[dictionary.block.eq("arrangement"), "feature"])
    for delay in config["announcement_sensitivity"]["delay_months"]:
        delayed = {c: replace_announcements(tables[c], registry, settings, delay=delay,
                                             recent=config["announcement_sensitivity"]["recent_months"]) for c in cutoffs}
        for fold in config["folds"]:
            a, b = fold["initial_fit_end"], fold["refit_end"]
            p, grid, meta = fit_fold(delayed[a], delayed[b], fold, {c: 0 for c in members[a]}, {c: 0 for c in members[b]},
                                    announcement_features, announcement_features, config["l2_grid"], "C_announcements")
            if delay == 0:
                prior = announcements_pred.loc[announcements_pred.fold.eq(fold["fold"]) & announcements_pred.model.eq("C_announcements")]
                np.testing.assert_allclose(p.prediction, prior.prediction, rtol=0, atol=1e-10)
            p["sensitivity"] = f"announcement_delay_{delay}m"; sensitivity.append(p)
            grids.extend({**r, "sensitivity": f"announcement_delay_{delay}m"} for r in grid)
            metadata.append({**meta, "sensitivity": f"announcement_delay_{delay}m"})
    print("ANNOUNCEMENT delay: exact baseline replay and +1 month complete", flush=True)
    stability, noisy_members = [], {}
    for fraction in config["refit_noise"]["fractions"]:
        for seed in config["refit_noise"]["seeds"]:
            for cutoff in cutoffs:
                mapping = fit_return_groups(tables[cutoff], cutoff, fit_start=config["fit_start"],
                                             k=config["peer_k"], noise_fraction=fraction, seed=seed)
                noisy_members[(fraction, seed, cutoff)] = mapping
                currencies = sorted(mapping)
                clean = np.array([members[cutoff][c] for c in currencies])
                noisy = np.array([mapping[c] for c in currencies])
                upper = np.triu_indices(len(currencies), 1)
                pair_changed = (clean[:, None] == clean[None, :]) != (noisy[:, None] == noisy[None, :])
                stability.append({"cutoff": cutoff, "noise_fraction": fraction, "seed": seed,
                                  "ari": adjusted_rand_score(clean, noisy), "changed_pair_fraction": float(pair_changed[upper].mean()),
                                  "memberships": mapping})
    noisy_predictions = []
    for fraction in config["refit_noise"]["fractions"]:
        for seed in config["refit_noise"]["seeds"]:
            altered = {}
            for cutoff in cutoffs:
                altered[cutoff] = replace_correlations(tables[cutoff], pairs, noisy_members[(fraction, seed, cutoff)], cutoff,
                                                        window=config["correlation_window"])[0]
            for fold in config["folds"]:
                a, b = fold["initial_fit_end"], fold["refit_end"]
                train_a, train_b = mature_mask(altered[a], a), mature_mask(altered[b], b)
                perturbed_a = perturb_training(altered[a], train_a, features, global_features, continuous, fraction=fraction, seed=seed)
                perturbed_b = perturb_training(altered[b], train_b, features, global_features, continuous, fraction=fraction, seed=seed)
                p, grid, meta = fit_fold(altered[a], altered[b], fold,
                                        noisy_members[(fraction, seed, a)], noisy_members[(fraction, seed, b)],
                                        selections[a], selections[b], config["l2_grid"], config["primary_new_model"],
                                        initial_training=perturbed_a, final_training=perturbed_b)
                p["noise_fraction"] = fraction; p["seed"] = seed; noisy_predictions.append(p)
                grids.extend({**r, "noise_fraction": fraction, "seed": seed} for r in grid)
                metadata.append({**meta, "noise_fraction": fraction, "seed": seed})
            print(f"ROUTING REFIT noise {fraction:.0%} seed {seed}: complete", flush=True)
        pd.concat(noisy_predictions, ignore_index=True).to_parquet(output / "routing_refit_predictions.parquet", index=False)
    selection_records, selection_predictions = [], []
    selection_spec = config["selection_noise"]
    cutoff = selection_spec["cutoff"]
    fold = next(f for f in config["folds"] if f["fold"] == selection_spec["evaluation_fold"])
    assert cutoff == fold["refit_end"]
    clean = tables[cutoff]; train = mature_mask(clean, cutoff)
    evaluate = mature_mask(clean, fold["evaluation_end"], after=cutoff)
    pooled = {c: 0 for c in members[cutoff]}
    prior = next(r for r in old_metadata if r["fold"] == fold["fold"] and r["model"] == "G_rfe10" and r["stage"] == "refit")
    penalty = prior["selected_penalty"]
    for seed in selection_spec["seeds"]:
        perturbed = perturb_training(clean, train, features, global_features, continuous, fraction=selection_spec["fraction"], seed=seed)
        print(f"SELECTION REFIT: original 43-to-10 forest, seed {seed}", flush=True)
        fits, records = fit_candidates(perturbed, train, features, pooled, [penalty], select=True,
                                       keep=old_config["rfe_keep"], forest=old_config["forest"])
        p = forecast_frame(clean, evaluate, fold["fold"], "G_rfe10", predict_groups(fits[penalty], clean.loc[evaluate], pooled))
        selected = records[0]["selected_features"]
        overlap = len(set(selected) & set(selections[cutoff])) / len(set(selected) | set(selections[cutoff]))
        selection_records.append({"cutoff": cutoff, "fold": fold["fold"], "seed": seed,
                                  "noise_fraction": selection_spec["fraction"], "jaccard": overlap,
                                  "selected_features": selected, "clean_selected_features": selections[cutoff],
                                  "penalty": penalty, "rmse": equal_currency_rmse(clean.loc[evaluate], p.prediction)})
        p["seed"] = seed; p["noise_fraction"] = selection_spec["fraction"]; selection_predictions.append(p)
        metadata.append({"model": "G_rfe10", "sensitivity": "selection_refit", "seed": seed,
                         "refit_end": cutoff, "refit_groups": export_fit(fits[penalty], records)})
    sens = pd.concat(sensitivity, ignore_index=True)
    noisy = pd.concat(noisy_predictions, ignore_index=True)
    # Every sensitivity preserves original scoring keys/targets, including incomplete rows.
    for _, frame in sens.groupby(["sensitivity", "model"]):
        for number, part in frame.groupby("fold"):
            ref = primary.loc[primary.fold.eq(number) & primary.model.eq("A_baseline"), ["origin", "currency", "actual"]].reset_index(drop=True)
            pd.testing.assert_frame_equal(ref, part[["origin", "currency", "actual"]].reset_index(drop=True))
    for _, frame in noisy.groupby(["noise_fraction", "seed"]):
        assert_matched(pd.concat([primary.loc[primary.model.eq("A_baseline")], frame], ignore_index=True))
    sens_fold, _ = metrics(sens, ("sensitivity", "fold", "model"))
    sens_aggregate, _ = metrics(sens, ("sensitivity", "model"))
    noise_fold, _ = metrics(noisy, ("noise_fraction", "seed", "fold", "model"))
    noise_aggregate, _ = metrics(noisy, ("noise_fraction", "seed", "model"))
    for name, table in [("sensitivity_fold.csv", sens_fold), ("sensitivity_aggregate.csv", sens_aggregate),
                        ("routing_refit_fold.csv", noise_fold), ("routing_refit_aggregate.csv", noise_aggregate),
                        ("window_coverage.csv", pd.DataFrame(coverage)), ("tuning_grid.csv", pd.DataFrame(grids)),
                        ("membership_stability.csv", pd.DataFrame([{k: v for k, v in r.items() if k != "memberships"} for r in stability]))]:
        table.to_csv(output / name, index=False)
    sens.to_parquet(output / "sensitivity_predictions.parquet", index=False)
    pd.concat(selection_predictions, ignore_index=True).to_parquet(output / "selection_refit_predictions.parquet", index=False)
    (output / "selection_stability.json").write_text(json.dumps(selection_records, indent=2) + "\n")
    (output / "perturbed_memberships.json").write_text(json.dumps(stability, indent=2) + "\n")
    (output / "fitted_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    source_paths = [CONFIG, base / "manifest.json", announcement_dir / "manifest.json", pair_path,
                    ROOT / "data/processed/forecast_dataset_v2/feature_dictionary.csv",
                    ROOT / "config/forecast_dataset_v2.json", ROOT / "config/currency_policy_events.json"]
    implementation = [Path(__file__).resolve(), ROOT / "scripts/run_literature_quick_win.py",
                      ROOT / "src/fx_forecasting/evaluation/iteration_stability.py",
                      ROOT / "src/fx_forecasting/evaluation/adapted_rfe.py",
                      ROOT / "src/fx_forecasting/data/currency_context.py", ROOT / "src/fx_forecasting/data/arrangements.py",
                      ROOT / "src/fx_forecasting/models/currency_clustering.py"]
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": config,
                "elapsed_seconds": time.monotonic() - started,
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
                "implementation_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in implementation},
                "versions": {"python": platform.python_version(), **{p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy"]}},
                "checks": {"prior_bundles_verified": True, "clean_replay": clean_checks,
                           "pooled_rfe_predictions_replayed_1e_10": True,
                           "announcement_predictions_replayed_1e_10": True,
                           "same_scoring_rows_and_targets": True, "training_targets_mature": True},
                "outputs": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("COMPLETE\n" + aggregate.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
