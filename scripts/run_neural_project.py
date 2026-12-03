"""Run the project's matched monthly neural/benchmark experiment from January 2010."""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fx_forecasting.evaluation.backtest import core_table, calibrate, fit_origin, train_mask
from fx_forecasting.evaluation.clustering_handoff import sha256
from fx_forecasting.evaluation.metrics import summarize_core, clark_west_by_currency

CONFIG = ROOT / "config/neural_project.json"
FIT_FILES = ["src/fx_forecasting/evaluation/backtest.py", "src/fx_forecasting/models/networks.py",
             "src/fx_forecasting/models/benchmarks.py", "src/fx_forecasting/data/panel.py",
             "src/fx_forecasting/data/rolling_features.py", "src/fx_forecasting/evaluation/grouping_screen.py",
             "scripts/run_neural_project.py"]


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def fingerprint(config):
    files = [CONFIG, ROOT / config["sample_config"], ROOT / config["observations"], *[ROOT / p for p in FIT_FILES]]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return digest, hashes


def prepare(config, output):
    digest, hashes = fingerprint(config)
    marker = output / "prepared.json"
    if marker.exists():
        prepared = json.loads(marker.read_text())
        if prepared["fingerprint"] != digest:
            raise ValueError("Fit code/config/input changed; use a new output bundle")
        if sha256(output / "inputs.parquet") != prepared["inputs_sha256"]:
            raise ValueError("Prepared inputs changed")
        return prepared
    output.mkdir(parents=True, exist_ok=True)
    table, panel = core_table(observations_path=ROOT / config["observations"], sample_path=ROOT / config["sample_config"])
    assert len(panel.fx.columns) == 39
    assert not set(panel.fx.columns) & {"AED", "HKD", "SAR", "USD"}
    currencies = sorted(panel.fx.columns)
    group_map = {r["currency"]: r["group"] for r in panel.config["currencies"]}
    assert sum(g == "advanced" for g in group_map.values()) == 16
    assert sum(g == "emerging_and_developing" for g in group_map.values()) == 23
    table.to_parquet(output / "inputs.parquet")
    panel.fx.to_parquet(output / "fx_masked.parquet")
    coverage, support = [], []
    periods = table.index.get_level_values("period")
    names = table.index.get_level_values("currency")
    for horizon in config["horizons"]:
        for origin in pd.period_range(config["evaluation_start"], panel.fx.index.max() - horizon, freq="M"):
            training = train_mask(table, horizon, origin, config["minimum_training_rows_per_currency"])
            supported = set(names[training])
            raw = np.asarray(table.eligible_input & np.isfinite(table[f"target_{horizon}m"]) & (periods == origin), dtype=bool)
            kept = raw & names.isin(supported)
            coverage.append({"horizon": horizon, "origin": str(origin), "raw_eligible": int(raw.sum()),
                             "matched_eligible": int(kept.sum()), "excluded_insufficient_history": int((raw & ~kept).sum())})
            for currency in currencies:
                take = kept & (names == currency)
                if take.any():
                    support.append({"horizon": horizon, "origin": str(origin), "currency": currency, "group": group_map[currency]})
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    pd.DataFrame(support).to_csv(output / "scored_support.csv", index=False)
    prepared = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "fingerprint": digest,
                "source_and_fit_sha256": hashes, "inputs_sha256": sha256(output / "inputs.parquet"),
                "currencies": currencies, "groups": group_map, "source_end": str(panel.fx.index.max()),
                "sample": panel.config, "versions": {"python": platform.python_version(),
                **{p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy"]}}}
    write_json(marker, prepared)
    return prepared


def run_case(config, output, prepared, horizon, credit):
    started = time.monotonic()
    case = output / f"h{horizon}_credit{int(credit)}"
    case.mkdir(exist_ok=True)
    complete = case / "complete.json"
    if complete.exists():
        marker = json.loads(complete.read_text())
        if marker["fingerprint"] != prepared["fingerprint"] or marker["horizon"] != horizon or marker["credit"] != credit:
            raise ValueError("Completed case fingerprint changed")
        for name, digest in marker["outputs"].items():
            assert sha256(case / name) == digest, name
        print(f"REUSE h={horizon}, credit={credit}: complete", flush=True)
        return
    table = pd.read_parquet(output / "inputs.parquet")
    currencies = prepared["currencies"]
    calibration_path = case / "calibration.json"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text())
        assert calibration["fingerprint"] == prepared["fingerprint"]
        assert calibration["horizon"] == horizon and calibration["credit"] == credit
    else:
        calibration = calibrate(table, horizon, credit, config, currencies)
        calibration["fingerprint"] = prepared["fingerprint"]
        write_json(calibration_path, calibration)
    calibration_sha = sha256(calibration_path)
    print(f"CALIBRATED h={horizon}, credit={credit}: epochs {calibration['epochs']}; elastic alpha {calibration['elastic_net']['alpha']}", flush=True)
    origins = list(pd.period_range(config["evaluation_start"], prepared["source_end"], freq="M"))
    periods = table.index.get_level_values("period")
    origins = [o for o in origins if (np.asarray((periods == o) & table.eligible_input & np.isfinite(table[f"target_{horizon}m"]))).any()]
    frames, records, last = [], [], None
    checkpoint = case / "checkpoint.json"
    if checkpoint.exists():
        marker = json.loads(checkpoint.read_text())
        assert marker["fingerprint"] == prepared["fingerprint"]
        assert marker["horizon"] == horizon and marker["credit"] == credit
        assert marker["calibration_sha256"] == calibration_sha
        assert sha256(case / marker["predictions_file"]) == marker["predictions_sha256"]
        assert sha256(case / marker["fits_file"]) == marker["fits_sha256"]
        frames = [pd.read_parquet(case / marker["predictions_file"])]
        records = json.loads((case / marker["fits_file"]).read_text())
        last = pd.Period(marker["last_origin"], "M")
    pending = [o for o in origins if last is None or o > last]
    for number, origin in enumerate(pending):
        frame, meta, parameters = fit_origin(table, horizon, credit, origin, config, calibration, currencies,
                                             save_parameters=origin == origins[-1])
        if frame.empty:
            continue
        frames.append(frame); records.append(meta)
        if parameters:
            np.savez_compressed(case / "final_network_parameters.npz", **parameters)
        if (number + 1) % config["runtime"]["checkpoint_every_origins"] == 0 or origin == origins[-1]:
            combined = pd.concat(frames, ignore_index=True)
            old_marker = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
            predictions_file = f"checkpoint-{origin}.parquet"
            fits_file = f"checkpoint-{origin}.json"
            temp = case / "checkpoint.tmp.parquet"
            combined.to_parquet(temp, index=False)
            os.replace(temp, case / predictions_file)
            write_json(case / fits_file, records)
            write_json(checkpoint, {"fingerprint": prepared["fingerprint"], "last_origin": str(origin),
                                    "horizon": horizon, "credit": credit, "calibration_sha256": calibration_sha,
                                    "predictions_file": predictions_file, "fits_file": fits_file,
                                    "predictions_sha256": sha256(case / predictions_file),
                                    "fits_sha256": sha256(case / fits_file)})
            if old_marker:
                for name in (old_marker["predictions_file"], old_marker["fits_file"]):
                    if name not in (predictions_file, fits_file):
                        (case / name).unlink(missing_ok=True)
            print(f"PROGRESS h={horizon}, credit={credit}: {origin}, {len(records)}/{len(origins)} origins, elapsed {time.monotonic()-started:.1f}s", flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    if predictions.duplicated(["origin", "currency", "horizon", "credit", "model", "seed"]).any():
        raise ValueError("Duplicate forecasts after checkpoint resume")
    predictions.to_parquet(case / "predictions.parquet", index=False)
    write_json(case / "fits.json", records)
    write_json(complete, {"fingerprint": prepared["fingerprint"], "horizon": horizon, "credit": credit,
                          "calibration_sha256": calibration_sha,
                          "created_at_utc": datetime.now(timezone.utc).isoformat(),
                          "elapsed_seconds": time.monotonic()-started, "origins": len(records),
                          "outputs": {p.name: sha256(p) for p in sorted(case.iterdir()) if p.is_file() and p.name != "complete.json"}})
    print(f"COMPLETE h={horizon}, credit={credit}, {len(predictions)} forecasts", flush=True)


def summarize(config, output, prepared):
    frames, cases = [], []
    for horizon in config["horizons"]:
        for credit in config["credit_modes"]:
            path = output / f"h{horizon}_credit{int(credit)}"
            marker = json.loads((path / "complete.json").read_text())
            assert marker["fingerprint"] == prepared["fingerprint"]
            for name, digest in marker["outputs"].items():
                assert sha256(path / name) == digest, (path, name)
            frames.append(pd.read_parquet(path / "predictions.parquet")); cases.append(path / "complete.json")
    predictions = pd.concat(frames, ignore_index=True)
    support = pd.read_csv(output / "scored_support.csv")
    inputs = pd.read_parquet(output / "inputs.parquet")
    expected_pairs = {(m, -1) for m in ("random_walk", "currency_mean", "ar1", "taylor", "elastic_net")}
    expected_pairs |= {("nn_" + a, s) for a in config["neural"]["architectures"] for s in [-1, *config["neural"]["seeds"]]}
    for horizon, data in predictions.groupby("horizon"):
        ref = data.loc[data.model.eq("random_walk") & ~data.credit, ["origin", "currency", "actual"]].reset_index(drop=True)
        expected = support.loc[support.horizon.eq(horizon), ["origin", "currency"]].sort_values(["origin", "currency"]).reset_index(drop=True)
        for _, mode in data.groupby("credit"):
            if set(zip(mode.model, mode.seed)) != expected_pairs:
                raise ValueError("A required model or seed is absent")
        for _, part in data.groupby(["credit", "model", "seed"]):
            pd.testing.assert_frame_equal(ref, part[["origin", "currency", "actual"]].reset_index(drop=True))
            pd.testing.assert_frame_equal(expected, part[["origin", "currency"]].sort_values(["origin", "currency"]).reset_index(drop=True))
            keys = pd.MultiIndex.from_arrays([pd.PeriodIndex(part.origin, freq="M"), part.currency], names=["period", "currency"])
            np.testing.assert_array_equal(part.actual, inputs[f"target_{horizon}m"].reindex(keys))
        for model in ["random_walk", "currency_mean", "ar1", "taylor"]:
            left = data.loc[data.model.eq(model) & ~data.credit, "prediction"].to_numpy()
            right = data.loc[data.model.eq(model) & data.credit, "prediction"].to_numpy()
            np.testing.assert_allclose(left, right, rtol=0, atol=1e-10)
        for credit, mode in data.groupby("credit"):
            for architecture in config["neural"]["architectures"]:
                network = mode.loc[mode.model.eq("nn_" + architecture)]
                ensemble = network.loc[network.seed.eq(-1), "prediction"].to_numpy()
                replicas = [network.loc[network.seed.eq(s), "prediction"].to_numpy() for s in config["neural"]["seeds"]]
                np.testing.assert_allclose(ensemble, np.mean(replicas, axis=0), rtol=0, atol=1e-12)
    summary, currency = summarize_core(predictions, prepared["groups"])
    primary = predictions.loc[predictions.seed.eq(-1)]
    cw = clark_west_by_currency(primary)
    cw12 = clark_west_by_currency(primary, hac_lag_rule=12)
    cw12["sensitivity"] = "fixed12_month_calendar_HAC"
    summary.to_csv(output / "summary.csv", index=False)
    currency.to_csv(output / "currency_metrics.csv", index=False)
    cw.to_csv(output / "clark_west.csv", index=False)
    cw12.to_csv(output / "clark_west_hac12.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    primary.to_parquet(output / "primary_predictions.parquet", index=False)
    # Timing audit is separate from all reported forecast errors.
    for case in cases:
        for record in json.loads((case.parent / "fits.json").read_text()):
            assert pd.Period(record["latest_training_endpoint"], "M") <= pd.Period(record["origin"], "M")
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": config,
                "fingerprint": prepared["fingerprint"], "versions": prepared["versions"],
                "source_and_fit_sha256": prepared["source_and_fit_sha256"],
                "analysis_implementation_sha256": {"src/fx_forecasting/evaluation/metrics.py": sha256(ROOT / "src/fx_forecasting/evaluation/metrics.py")},
                "case_manifests": {str(p.relative_to(ROOT)): sha256(p) for p in cases},
                "checks": {"matched_credit_and_model_scoring": True, "mature_training_targets": True,
                           "pre2010_only_hyperparameter_calibration": True, "three_seed_ensemble_not_best_seed": True,
                           "original_target_units_unclipped": True, "no_clustering_RFE_or_regime_predictors": True},
                "outputs": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    write_json(output / "manifest.json", manifest)
    print("SUMMARY\n" + summary.loc[summary.seed.eq(-1) & summary.group.eq("all"),
          ["model", "horizon", "credit", "mean_currency_rmse_ratio_vs_rw", "n_currencies_beating_rw", "direction_accuracy"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--case", help="One independent case: horizon:credit (e.g.1:0)")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    output = ROOT / config["output_bundle"]
    prepared = prepare(config, output)
    if args.case:
        horizon, credit = map(int, args.case.split(":"))
        if horizon not in config["horizons"] or bool(credit) not in config["credit_modes"] or credit not in (0, 1):
            raise ValueError("Case outside the frozen specification")
        run_case(config, output, prepared, horizon, bool(credit))
    elif args.summarize:
        summarize(config, output, prepared)
    elif not args.prepare:
        for horizon in config["horizons"]:
            for credit in config["credit_modes"]:
                run_case(config, output, prepared, horizon, credit)
        summarize(config, output, prepared)
