"""Verify and rescore the core forecast cache from the Prompt 2 checkout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fx_forecasting.evaluation.metrics import summarize_core

CASE_KEYS = ["horizon", "credit"]
OBSERVATION_KEYS = ["origin", "currency"]
MODEL_KEYS = [*CASE_KEYS, "model", "seed"]
CONTROL_MODELS = ("random_walk", "currency_mean", "ar1", "taylor", "elastic_net")
RATIO = "mean_currency_rmse_ratio_vs_rw"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def verify_inputs(checkout, cache, prepared):
    manifest = load_json(cache / "manifest.json")
    assert prepared["fingerprint"] == manifest["fingerprint"]
    assert prepared["source_and_fit_sha256"] == manifest["source_and_fit_sha256"]
    verified = {}
    for name, value in prepared["source_and_fit_sha256"].items():
        assert sha256(checkout / name) == value, name
        verified[name] = value
    for name, value in manifest["analysis_implementation_sha256"].items():
        assert sha256(checkout / name) == value, name
        verified[name] = value
    for name in ("predictions.parquet", "primary_predictions.parquet", "inputs.parquet",
                 "scored_support.csv", "fx_masked.parquet", "summary.csv", "prepared.json", "coverage.csv"):
        expected = manifest["outputs"].get(name)
        actual = sha256(cache / name)
        if expected is not None:
            assert actual == expected, name
        if name == "inputs.parquet":
            assert actual == prepared["inputs_sha256"]
        verified[name] = actual
    verified["manifest.json"] = sha256(cache / "manifest.json")
    return manifest, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    arguments = parser.parse_args()
    checkout, cache, out = arguments.checkout, arguments.cache, arguments.out
    prepared = load_json(cache / "prepared.json")
    manifest, verified = verify_inputs(checkout, cache, prepared)
    predictions = pd.read_parquet(cache / "predictions.parquet")
    inputs = pd.read_parquet(cache / "inputs.parquet")
    fx = pd.read_parquet(cache / "fx_masked.parquet")
    saved_support = pd.read_csv(cache / "scored_support.csv")
    fresh_support = pd.read_csv(checkout / manifest["settings"]["output_bundle"] / "scored_support.csv")
    pd.testing.assert_frame_equal(saved_support, fresh_support)
    fresh_inputs = pd.read_parquet(checkout / manifest["settings"]["output_bundle"] / "inputs.parquet")
    pd.testing.assert_frame_equal(inputs, fresh_inputs, check_exact=True)
    case_markers = {}
    calibration_rows = []
    for original_path, expected_hash in manifest["case_manifests"].items():
        relative = Path(original_path).relative_to(manifest["settings"]["output_bundle"])
        marker_path = cache / relative
        assert sha256(marker_path) == expected_hash, relative
        marker = load_json(marker_path)
        assert marker["fingerprint"] == prepared["fingerprint"], relative
        horizon, credit = marker["horizon"], marker["credit"]
        case_markers[(horizon, credit)] = marker
        verified[str(relative)] = expected_hash
        for name, digest in marker["outputs"].items():
            payload = relative.parent / name
            assert sha256(cache / payload) == digest, payload
            verified[str(payload)] = digest
        timing = load_json(marker_path.parent / "fits.json")
        assert len(timing) == marker["origins"]
        for fit in timing:
            assert pd.Period(fit["latest_training_endpoint"], "M") <= pd.Period(fit["origin"], "M")
        calibration = load_json(marker_path.parent / "calibration.json")
        assert calibration["fingerprint"] == prepared["fingerprint"]
        assert (calibration["horizon"], calibration["credit"]) == (horizon, credit)
        assert calibration["calibration"] == manifest["settings"]["calibration"]
        assert calibration["latest_training_endpoint"] <= calibration["calibration"]["initial_fit_end"]
        assert calibration["latest_validation_endpoint"] <= calibration["calibration"]["validation_target_end"]
        calibration_rows.append({
            "horizon": horizon, "credit": credit, "training_rows": calibration["training_rows"],
            "validation_rows": calibration["validation_rows"], "training_currencies": calibration["training_currencies"],
            "latest_training_endpoint": calibration["latest_training_endpoint"],
            "latest_validation_endpoint": calibration["latest_validation_endpoint"],
            **{f"{model}_epochs": count for model, count in calibration["epochs"].items()},
            "elastic_net_alpha": calibration["elastic_net"]["alpha"],
            "elastic_net_l1_ratio": calibration["elastic_net"]["l1_ratio"],
        })
    keyed = [*MODEL_KEYS, *OBSERVATION_KEYS]
    assert predictions[keyed].notna().all().all()
    assert not predictions.duplicated(keyed).any()
    assert np.isfinite(predictions[["actual", "prediction"]]).all().all()
    expected_pairs = {(model, -1) for model in CONTROL_MODELS}
    settings = manifest["settings"]
    neural = settings["neural"]
    expected_pairs.update(
        (f"nn_{architecture}", seed)
        for architecture in neural["architectures"] for seed in [-1, *neural["seeds"]]
    )
    assert set(map(tuple, predictions[CASE_KEYS].drop_duplicates().to_numpy())) == {
        (horizon, credit) for horizon in settings["horizons"] for credit in settings["credit_modes"]
    }
    case_metadata = []
    for horizon, group in predictions.groupby("horizon"):
        expected = saved_support.loc[saved_support.horizon.eq(horizon), OBSERVATION_KEYS]
        expected = expected.sort_values(OBSERVATION_KEYS).reset_index(drop=True)
        periods = pd.PeriodIndex(expected.origin, freq="M")
        endpoints = periods + horizon
        assert endpoints.max() <= pd.Period(prepared["source_end"], "M")
        keys = pd.MultiIndex.from_arrays([periods, expected.currency], names=inputs.index.names)
        endpoint_keys = pd.MultiIndex.from_arrays([endpoints, expected.currency], names=inputs.index.names)
        cached_actual = inputs.loc[keys, f"target_{horizon}m"].to_numpy()
        log_fx = np.log(fx).stack()
        reconstructed_actual = 100 * (log_fx.reindex(endpoint_keys).to_numpy() - log_fx.reindex(keys).to_numpy())
        np.testing.assert_array_equal(cached_actual, reconstructed_actual)
        for credit, mode in group.groupby("credit"):
            assert set(zip(mode.model, mode.seed)) == expected_pairs
            for _, model_seed in mode.groupby(["model", "seed"]):
                ordered = model_seed.sort_values(OBSERVATION_KEYS).reset_index(drop=True)
                pd.testing.assert_frame_equal(ordered[OBSERVATION_KEYS], expected, check_dtype=False)
                np.testing.assert_array_equal(ordered.actual, cached_actual)
            for architecture in neural["architectures"]:
                network = mode.loc[mode.model.eq(f"nn_{architecture}")]
                seed_predictions = network.pivot(index=OBSERVATION_KEYS, columns="seed", values="prediction")
                np.testing.assert_allclose(seed_predictions[-1], seed_predictions[neural["seeds"]].mean(axis=1),
                                           rtol=0, atol=1e-12)
            case_metadata.append({
                "horizon": horizon, "credit": credit, "n_origins": len(periods.unique()),
                "first_origin": str(periods.min()), "last_origin": str(periods.max()),
                "last_target_end": str(endpoints.max()), "n_currencies": expected.currency.nunique(),
                "scored_rows_per_model_seed": len(expected), "forecast_rows_all_models_seeds": len(mode),
                "saved_fit_elapsed_seconds": case_markers[(horizon, credit)]["elapsed_seconds"],
            })
        basic = group.loc[group.model.isin(CONTROL_MODELS[:-1])]
        matched_controls = basic.pivot(index=[*OBSERVATION_KEYS, "model"], columns="credit", values="prediction")
        np.testing.assert_allclose(matched_controls[False], matched_controls[True], rtol=0, atol=1e-10)
    primary = predictions.loc[predictions.seed.eq(-1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(primary, pd.read_parquet(cache / "primary_predictions.parquet"), check_exact=True)
    summary, _ = summarize_core(predictions, prepared["groups"])
    headline = summary.loc[summary.seed.eq(-1) & summary.group.eq("all")].copy()
    saved = pd.read_csv(cache / "summary.csv", float_precision="round_trip")
    saved = saved.loc[saved.seed.eq(-1) & saved.group.eq("all")]
    comparison = headline.merge(saved, on=MODEL_KEYS, suffixes=("_regenerated", "_saved"), validate="one_to_one")
    assert len(comparison) == len(headline) == len(saved) == 48
    for col in headline.select_dtypes(include="number").columns.difference(MODEL_KEYS):
        np.testing.assert_allclose(comparison[f"{col}_regenerated"], comparison[f"{col}_saved"],
                                   rtol=1e-12, atol=1e-12)
    # Independently compute each currency's MSE ratio, take its square root, and average currencies equally.
    squared = primary.assign(model_se=(primary.actual - primary.prediction).pow(2), rw_se=primary.actual.pow(2))
    by_currency = squared.groupby([*MODEL_KEYS, "currency"])[["model_se", "rw_se"]].mean()
    assert by_currency.rw_se.gt(0).all()
    independently_scored = np.sqrt(by_currency.model_se / by_currency.rw_se).groupby(MODEL_KEYS).mean()
    comparison = comparison.set_index(MODEL_KEYS)
    comparison["independent_currency_rmse_ratio"] = independently_scored
    comparison["delta_vs_saved"] = comparison[f"{RATIO}_regenerated"] - comparison[f"{RATIO}_saved"]
    np.testing.assert_allclose(comparison[f"{RATIO}_regenerated"], comparison.independent_currency_rmse_ratio,
                               rtol=0, atol=1e-12)
    headline["extra_rmse_pct"] = 100 * (headline[RATIO] - 1)
    headline.to_csv(out / "headline_long.csv", index=False)
    comparison.to_csv(out / "saved_comparison.csv")
    matrix = headline.pivot(index=CASE_KEYS, columns="model", values="extra_rmse_pct")
    matrix.to_csv(out / "headline_six_cases.csv")
    pd.DataFrame(case_metadata).to_csv(out / "case_support.csv", index=False)
    pd.DataFrame(calibration_rows).sort_values(CASE_KEYS).to_csv(out / "calibration_checks.csv", index=False)
    (out / "verified_hashes.json").write_text(json.dumps(verified, indent=2) + "\n")
    print(f"Verified {len(predictions):,} forecast rows and {len(primary):,} primary rows")
    print(f"Maximum absolute headline ratio delta vs saved = {comparison.delta_vs_saved.abs().max():.3g}")
    print(matrix.to_string(float_format="{:+.6f}".format))


if __name__ == "__main__":
    main()
