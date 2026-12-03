"""Diagnose the existing 18-month candidate, rerun selection, then shrink if needed."""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from fx_forecasting.evaluation.adapted_rfe import fit_candidates, predict_groups, mature_mask, metrics
from fx_forecasting.evaluation.clustering_handoff import sha256
from fx_forecasting.evaluation.iteration_stability import replace_correlations
from fx_forecasting.evaluation.forecast_angles import (
    currency_mean_predictions, select_blend, make_strata, analyze_forecasts,
)
from run_clustering_iteration import validate_bundle, fit_fold, forecast_frame, export_fit, assert_matched
from run_literature_quick_win import bootstrap_differences

CONFIG = ROOT / "config/forecast_diagnostics.json"


def progression_gate(predictions, intervals, spec):
    aggregate, currency = metrics(predictions, ("model",))
    aggregate = aggregate.set_index("model")
    candidate, reference = spec["candidate"], spec["reference"]
    by = currency.pivot(index="currency", columns="model", values="rmse")
    fold, _ = metrics(predictions)
    fold = fold.pivot(index="fold", columns="model", values="rmse")
    comparisons = intervals.loc[intervals.model.eq(candidate) & intervals.reference.eq(reference)]
    if set(comparisons.block_months) != {6, 12}:
        raise ValueError("Both predefined dependence blocks are required")
    criteria = {
        "aggregate_rmse_lower": bool(aggregate.loc[candidate, "rmse"] < aggregate.loc[reference, "rmse"]),
        "aggregate_mae_lower": bool(aggregate.loc[candidate, "mae"] < aggregate.loc[reference, "mae"]),
        "at_least_two_fold_wins": bool((fold[candidate] < fold[reference]).sum() >= spec["minimum_fold_wins"]),
        "at_least_twenty_currency_wins": bool((by[candidate] < by[reference]).sum() >= spec["minimum_currency_wins"]),
        "both_conditional_upper_bounds_negative": bool(comparisons.conditional_block_high.lt(0).all()),
    }
    return {"passed": all(criteria.values()), "criteria": criteria,
            "currency_wins": int((by[candidate] < by[reference]).sum()),
            "fold_wins": int((fold[candidate] < fold[reference]).sum()),
            "scope": "Retrospective exploratory progression gate; not formal post-selection inference"}


def fit_blended_fold(initial, final, fold, initial_members, final_members,
                     initial_features, final_features, penalties, weights, name):
    train = mature_mask(initial, fold["initial_fit_end"])
    tune = mature_mask(initial, fold["refit_end"], after=fold["initial_fit_end"])
    refit = mature_mask(final, fold["refit_end"])
    evaluate = mature_mask(final, fold["evaluation_end"], after=fold["refit_end"])
    candidates, records = fit_candidates(initial, train, initial_features, initial_members, penalties)
    tuned = initial.loc[tune]
    mean_tune = currency_mean_predictions(initial, train, tuned)
    candidate_predictions = {p: predict_groups(fits, tuned, initial_members) for p, fits in candidates.items()}
    (weight, penalty, score), grid = select_blend(tuned, candidate_predictions, mean_tune, weights)
    fits, refit_records = fit_candidates(final, refit, final_features, final_members, [penalty])
    mean_eval = currency_mean_predictions(final, refit, final.loc[evaluate])
    learned_eval = predict_groups(fits[penalty], final.loc[evaluate], final_members)
    prediction = weight * learned_eval + (1 - weight) * mean_eval
    metadata = {"fold": fold["fold"], "model": name, "weight": weight, "penalty": penalty,
                "tuning_rmse": score, "initial_fit_end": fold["initial_fit_end"], "refit_end": fold["refit_end"],
                "initial_features": list(initial_features), "refit_features": list(final_features),
                "initial_groups": export_fit(candidates[penalty], records),
                "refit_groups": export_fit(fits[penalty], refit_records),
                "mean_forecast_from_mature_training_targets_only": True}
    return forecast_frame(final, evaluate, fold["fold"], name, prediction), grid.assign(fold=fold["fold"], model=name), metadata


def interval_tables(predictions, pairs, config):
    frames = []
    for block in config["uncertainty"]["block_months"]:
        settings = {**config["uncertainty"], "block_months": block}
        part = bootstrap_differences(predictions, pairs, settings)
        part["block_months"] = block
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def write_analysis_tables(angles, strata, output):
    """Keep subgroup metrics distinct from the row-level diagnostic labels."""
    for name, table in angles.items():
        filename = "strata_summary" if name == "strata" else name
        table.to_csv(output / f"{filename}.csv", index=False)
    strata.to_csv(output / "strata.csv", index=False)


def refresh_analysis(output, *, fit_source_snapshot=None):
    """Recompute diagnostics from verified predictions without repeating fits."""
    started = time.monotonic()
    manifest = json.loads((output / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if sha256(output / name) != digest:
            raise ValueError(f"Changed result before analysis refresh: {name}")
    for name, digest in manifest["source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Changed input before analysis refresh: {name}")
    runner = str(Path(__file__).resolve().relative_to(ROOT))
    for name, digest in manifest["implementation_sha256"].items():
        if name != runner and sha256(ROOT / name) != digest:
            raise ValueError(f"Changed fitting dependency: {name}")
    original_sha = manifest["implementation_sha256"][runner]
    if sha256(Path(__file__).resolve()) != original_sha:
        if fit_source_snapshot is None or sha256(fit_source_snapshot) != original_sha:
            raise ValueError("A changed runner requires its exact archived fitting source")
        archive = output / "fit_runner_snapshot.py"
        archive.write_bytes(Path(fit_source_snapshot).read_bytes())
        manifest["fit_provenance"] = {"runner_sha256": original_sha,
                                      "archived_source": archive.name,
                                      "scope": "Model fits unchanged; subsequent source change separates subgroup summary from raw labels and adds cached-analysis refresh"}
    predictions = pd.read_parquet(output / "predictions.parquet")
    strata = pd.read_csv(output / "strata.csv")
    angles = analyze_forecasts(predictions, strata, reference="currency_mean")
    write_analysis_tables(angles, strata, output)
    manifest["implementation_sha256"][runner] = sha256(Path(__file__).resolve())
    manifest["checks"]["raw_strata_and_summary_saved_separately"] = True
    manifest["analysis_refresh"] = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "elapsed_seconds": time.monotonic() - started,
                                    "model_refits": 0, "verified_existing_predictions": True}
    manifest["outputs"] = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("ANALYSIS REFRESH COMPLETE: subgroup summary and raw labels retained; no model refits", flush=True)


def main():
    started = time.monotonic()
    config = json.loads(CONFIG.read_text())
    base, previous = ROOT / config["base_bundle"], ROOT / config["iteration_bundle"]
    for folder in (base, previous):
        manifest = validate_bundle(folder)
        for name, digest in manifest["implementation_sha256"].items():
            if sha256(ROOT / name) != digest:
                raise ValueError(f"Previous implementation changed: {name}")
    output = ROOT / config["output_bundle"]
    output.mkdir(parents=True, exist_ok=True)
    old_config = json.loads((base / "settings.json").read_text())
    assert config["horizon"] == old_config["horizon"] == 3
    assert config["forest"] == old_config["forest"]
    dictionary_path = ROOT / "data/processed/forecast_dataset_v2/feature_dictionary.csv"
    features = tuple(pd.read_csv(dictionary_path).feature)
    assert len(features) == 43
    pairs = pd.read_parquet(ROOT / config["pair_cache"])
    pairs = pairs.loc[pairs.return_view.eq("raw") & pairs.window.eq(config["correlation_window"])].copy()
    cutoffs = sorted({f[k] for f in config["folds"] for k in ("initial_fit_end", "refit_end")})
    tables, members, selections, selection_records, thresholds = {}, {}, {}, [], []
    currencies = None
    for cutoff in cutoffs:
        source = pd.read_parquet(base / f"inputs_{cutoff}.parquet")
        membership = pd.read_csv(base / f"memberships_{cutoff}.csv")
        members[cutoff] = dict(zip(membership.currency, membership.cluster.astype(int)))
        currencies = tuple(sorted(members[cutoff]))
        table, threshold = replace_correlations(source, pairs, members[cutoff], cutoff,
                                                window=config["correlation_window"])
        pd.testing.assert_frame_equal(table[["target", "target_endpoint", "eligible_input"]],
                                      source[["target", "target_endpoint", "eligible_input"]])
        tables[cutoff] = table
        threshold["fit_end"] = cutoff; thresholds.append(threshold)
        train = mature_mask(table, cutoff)
        print(f"ROUND 1: 18-month full 43-to-10 selection through {cutoff}", flush=True)
        _, record = fit_candidates(table, train, features, {c: 0 for c in currencies}, [1.0],
                                    select=True, keep=config["rfe_keep"], forest=config["forest"])
        selections[cutoff] = tuple(record[0]["selected_features"])
        selection_records.append({"fit_end": cutoff, "groups": record})
        assert pd.Period(record[0]["training_last_endpoint"], "M") <= pd.Period(cutoff, "M")
    primary = pd.read_parquet(previous / "predictions.parquet")
    retained = ["G_rfe10", "I_cluster_rfe10", "J_cluster_pooled_selection", "currency_mean", "zero_change"]
    frames = [primary.loc[primary.model.isin(retained)].copy()]
    sensitivities = pd.read_parquet(previous / "sensitivity_predictions.parquet")
    for original, name in [("J_cluster_pooled_selection", "J_grouped18_fixed9selection"),
                            ("B_correlations", "B_pooled18_correlations")]:
        frame = sensitivities.loc[sensitivities.model.eq(original) & sensitivities.sensitivity.eq("window_18m")].drop(columns="sensitivity").copy()
        frame["model"] = name; frames.append(frame)
    grid_records, metadata = [], []
    strata = []
    for fold in config["folds"]:
        a, b = fold["initial_fit_end"], fold["refit_end"]
        strata.append(make_strata(tables[b], fold))
        for name, grouped in [("K_pooled18_reselected", False), ("L_grouped18_reselected", True)]:
            p, grid, meta = fit_fold(tables[a], tables[b], fold,
                                    members[a] if grouped else {c: 0 for c in currencies},
                                    members[b] if grouped else {c: 0 for c in currencies},
                                    selections[a], selections[b], config["l2_grid"], name)
            frames.append(p); grid_records.extend(grid); metadata.append(meta)
        evaluate = mature_mask(tables[b], fold["evaluation_end"], after=b)
        refit = mature_mask(tables[b], b)
        old = primary.loc[primary.fold.eq(fold["fold"]) & primary.model.eq("currency_mean")]
        np.testing.assert_allclose(currency_mean_predictions(tables[b], refit, tables[b].loc[evaluate]), old.prediction, rtol=0, atol=1e-10)
        print(f"ROUND 1: fold {fold['fold']} pooled/grouped fits complete", flush=True)
    round1 = pd.concat(frames, ignore_index=True)
    # Existing scoring guard accepts a different named reference explicitly.
    assert_matched(round1, reference="currency_mean")
    pairs_to_compare = [("L_grouped18_reselected", "currency_mean"),
                        ("L_grouped18_reselected", "K_pooled18_reselected"),
                        ("L_grouped18_reselected", "J_grouped18_fixed9selection"),
                        ("J_grouped18_fixed9selection", "currency_mean")]
    intervals = interval_tables(round1, pairs_to_compare, config)
    decision = progression_gate(round1, intervals, config["progression_gate"])
    (output / "round1_gate.json").write_text(json.dumps(decision, indent=2) + "\n")
    round1.to_parquet(output / "round1_predictions.parquet", index=False)
    print("ROUND 1 GATE: " + json.dumps(decision), flush=True)
    blend_grids = []
    if not decision["passed"]:
        for fold in config["folds"]:
            a, b = fold["initial_fit_end"], fold["refit_end"]
            p, grid, meta = fit_blended_fold(tables[a], tables[b], fold, members[a], members[b],
                                           selections[a], selections[b], config["l2_grid"],
                                           config["round_2"]["weights"], config["round_2"]["model"])
            frames.append(p); blend_grids.append(grid); metadata.append(meta)
            print(f"ROUND 2 fold {fold['fold']}: tuning-selected learned weight {meta['weight']}, penalty {meta['penalty']}", flush=True)
        combined = pd.concat(frames, ignore_index=True)
        pairs_to_compare += [(config["round_2"]["model"], "currency_mean"),
                             (config["round_2"]["model"], "L_grouped18_reselected")]
        intervals = interval_tables(combined, pairs_to_compare, config)
    else:
        combined = round1
    assert_matched(combined, reference="currency_mean")
    strata = pd.concat(strata, ignore_index=True)
    angles = analyze_forecasts(combined, strata, reference="currency_mean")
    write_analysis_tables(angles, strata, output)
    combined.to_parquet(output / "predictions.parquet", index=False)
    intervals.to_csv(output / "paired_differences.csv", index=False)
    pd.DataFrame(grid_records).to_csv(output / "tuning_grid.csv", index=False)
    if blend_grids:
        pd.concat(blend_grids, ignore_index=True).to_csv(output / "blend_tuning_grid.csv", index=False)
    pd.concat(thresholds, ignore_index=True).to_csv(output / "correlation_thresholds.csv", index=False)
    (output / "selected_features.json").write_text(json.dumps(selection_records, indent=2) + "\n")
    (output / "fitted_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    sources = [CONFIG, base / "manifest.json", previous / "manifest.json", dictionary_path,
               ROOT / config["pair_cache"]]
    implementation = [Path(__file__).resolve(), ROOT / "src/fx_forecasting/evaluation/forecast_angles.py",
                      ROOT / "src/fx_forecasting/evaluation/adapted_rfe.py",
                      ROOT / "src/fx_forecasting/evaluation/iteration_stability.py",
                      ROOT / "scripts/run_clustering_iteration.py", ROOT / "scripts/run_literature_quick_win.py"]
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": config,
                "elapsed_seconds": time.monotonic() - started,
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
                "implementation_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in implementation},
                "versions": {"python": platform.python_version(), **{p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy"]}},
                "checks": {"previous_bundles_and_implementation_verified": True, "same_keys_and_targets": True,
                           "four_dated_full_candidate_selections": True, "training_targets_mature": True,
                           "original_currency_mean_replayed_1e_10": True, "conditional_round2_trigger_recorded": True,
                           "raw_strata_and_summary_saved_separately": True},
                "round1_gate": decision,
                "outputs": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("COMPLETE\n" + angles["aggregate"].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-only", action="store_true", help="Refresh diagnostics from verified saved predictions")
    parser.add_argument("--fit-source-snapshot", type=Path, help="Exact fitting source required when the runner changed")
    args = parser.parse_args()
    if args.analysis_only:
        config = json.loads(CONFIG.read_text())
        refresh_analysis(ROOT / config["output_bundle"], fit_source_snapshot=args.fit_source_snapshot)
    else:
        main()
