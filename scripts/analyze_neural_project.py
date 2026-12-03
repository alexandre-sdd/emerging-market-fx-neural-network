"""Dependence-aware analysis of the frozen core forecasts; never refit models."""

from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fx_forecasting.evaluation.clustering_handoff import sha256
from fx_forecasting.evaluation.metrics import summarize_core


def ratio_scores(squared_errors, reference):
    rmse = np.sqrt(np.nanmean(squared_errors, axis=0))
    denominator = rmse[:, reference]
    if not np.isfinite(rmse).all() or not (denominator > 0).all():
        raise ValueError("Bootstrap draw lacks finite currency errors")
    return (rmse / denominator[:, None]).mean(axis=0)


def bootstrapped_ratios(frame, settings, *, reference="random_walk"):
    models = sorted(frame.model.unique())
    months = sorted(frame.origin.unique())
    currencies = sorted(frame.currency.unique())
    squared = frame.assign(square=(frame.actual-frame.prediction)**2).pivot(index=["origin", "currency"], columns="model", values="square")
    index = pd.MultiIndex.from_product([months, currencies], names=["origin", "currency"])
    cube = squared.reindex(index)[models].to_numpy().reshape(len(months), len(currencies), len(models))
    r = models.index(reference)
    point = ratio_scores(cube, r)
    rng = np.random.default_rng(settings["seed"])
    draws = []
    attempts = 0
    block = settings["block_months"]
    while len(draws) < settings["reps"]:
        starts = rng.integers(0, max(1, len(months)-block+1), size=int(np.ceil(len(months)/block)))
        take = np.concatenate([np.arange(s, min(len(months), s+block)) for s in starts])[:len(months)]
        attempts += 1
        try:
            draws.append(ratio_scores(cube[take], r))
        except ValueError:
            if attempts > settings["reps"] * 3:
                raise
    return models, point, np.array(draws)


def holm_reference(values):
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid):
        order = valid[np.argsort(values[valid])]
        out[order] = np.minimum(1, np.maximum.accumulate(values[order]*(len(valid)-np.arange(len(valid)))))
    return out


def main():
    config = json.loads((ROOT / "config/neural_project.json").read_text())
    output = ROOT / config["output_bundle"]
    manifest = json.loads((output / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        assert sha256(output / name) == digest, name
    for name, digest in manifest["source_and_fit_sha256"].items():
        assert sha256(ROOT / name) == digest, name
    for name, digest in manifest["case_manifests"].items():
        assert sha256(ROOT / name) == digest, name
    groups = json.loads((output / "prepared.json").read_text())["groups"]
    predictions = pd.read_parquet(output / "primary_predictions.parquet")
    predictions["group"] = predictions.currency.map(groups)
    summary = pd.read_csv(output / "summary.csv")
    periods = [("2010-2014", "2010-01", "2014-12"), ("2015-2019", "2015-01", "2019-12"),
               ("2020-2026", "2020-01", "2026-12")]
    period_tables, annual_tables = [], []
    for label, start, end in periods:
        p, _ = summarize_core(predictions.loc[predictions.origin.between(start, end)], groups)
        p["period"] = label; period_tables.append(p)
    for year in sorted(predictions.origin.str[:4].unique()):
        p, _ = summarize_core(predictions.loc[predictions.origin.str.startswith(year)], groups)
        p["year"] = int(year); annual_tables.append(p)
    pd.concat(period_tables, ignore_index=True).to_csv(output / "period_summary.csv", index=False)
    pd.concat(annual_tables, ignore_index=True).to_csv(output / "annual_summary.csv", index=False)
    neural_seeds = summary.loc[summary.seed.ge(0)]
    seed_variation = neural_seeds.groupby(["model", "horizon", "credit", "group"]).mean_currency_rmse_ratio_vs_rw.agg(
        min_ratio="min", max_ratio="max", sd_ratio="std").reset_index()
    seed_variation.to_csv(output / "seed_variation.csv", index=False)
    intervals, credit_effects = [], []
    settings = config["inference"]["bootstrap"]
    for horizon, all_h in predictions.groupby("horizon"):
        for group in ["all", "advanced", "emerging_and_developing"]:
            selected = all_h if group == "all" else all_h.loc[all_h.group.eq(group)]
            for credit, frame in selected.groupby("credit"):
                names, point, draws = bootstrapped_ratios(frame, settings)
                for i, model in enumerate(names):
                    expected = summary.loc[summary.model.eq(model) & summary.horizon.eq(horizon) & summary.credit.eq(credit)
                                           & summary.group.eq(group) & summary.seed.eq(-1), "mean_currency_rmse_ratio_vs_rw"].iloc[0]
                    np.testing.assert_allclose(point[i], expected, rtol=0, atol=1e-10)
                    for reference in ["random_walk", "elastic_net", "currency_mean"]:
                        if reference == model:
                            continue
                        j = names.index(reference)
                        low, high = np.quantile(draws[:, i] - draws[:, j], [.025, .975])
                        intervals.append({"model": model, "reference": reference, "horizon": horizon, "credit": bool(credit),
                                          "group": group, "point_difference": point[i]-point[j], "low": low, "high": high})
            joined = selected.copy()
            joined["model"] = joined.model + "__credit" + joined.credit.astype(int).astype(str)
            names, point, draws = bootstrapped_ratios(joined, settings, reference="random_walk__credit0")
            for model in sorted(selected.model.unique()):
                i, j = names.index(model + "__credit1"), names.index(model + "__credit0")
                low, high = np.quantile(draws[:, i]-draws[:, j], [.025, .975])
                credit_effects.append({"model": model, "horizon": horizon, "group": group,
                                       "point_difference": point[i]-point[j], "low": low, "high": high})
            print(f"BLOCK ANALYSIS h={horizon}, group={group}: complete", flush=True)
    pd.DataFrame(intervals).to_csv(output / "conditional_intervals.csv", index=False)
    pd.DataFrame(credit_effects).to_csv(output / "credit_effect.csv", index=False)
    cw = pd.read_csv(output / "clark_west.csv")
    cw["holm_p_nominal"] = cw.groupby(["model", "horizon", "credit"]).one_sided_p_nominal.transform(holm_reference)
    cw["group"] = cw.currency.map(groups)
    cw.to_csv(output / "clark_west_with_holm.csv", index=False)
    records = []
    for (model, horizon, credit), frame in cw.groupby(["model", "horizon", "credit"]):
        for group in ["all", "advanced", "emerging_and_developing"]:
            part = frame if group == "all" else frame.loc[frame.group.eq(group)]
            valid = int(part.one_sided_p_nominal.notna().sum())
            records.append({"model": model, "horizon": horizon, "credit": bool(credit), "group": group,
                            "n_tests": int(part.statistic.notna().sum()), "n_nominal_p": valid,
                            "nominal_below_05": int(part.one_sided_p_nominal.lt(.05).sum()) if valid else None,
                            "holm_below_05": int(part.holm_p_nominal.lt(.05).sum()) if valid else None,
                            "median_statistic": float(part.statistic.median())})
    pd.DataFrame(records).to_csv(output / "cw_summary.csv", index=False)
    names = ["period_summary.csv", "annual_summary.csv", "seed_variation.csv", "conditional_intervals.csv",
             "credit_effect.csv", "clark_west_with_holm.csv", "cw_summary.csv"]
    analysis = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "fit_manifest_sha256": sha256(output / "manifest.json"),
                "implementation_sha256": {str(Path(__file__).resolve().relative_to(ROOT)): sha256(Path(__file__).resolve()),
                                          "src/fx_forecasting/evaluation/metrics.py": sha256(ROOT / "src/fx_forecasting/evaluation/metrics.py")},
                "settings": settings, "model_refits": 0,
                "inference_scope": "Conditional paired blocks; nominal OLS CW references only; no formal neural/elastic-net p-values",
                "outputs": {name: sha256(output / name) for name in names}}
    (output / "analysis_manifest.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print("ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
