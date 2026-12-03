"""Versioned monthly research panel and fixed-channel forecasting tensors.

The source snapshot is revised BIS history. Reference lags are documented
availability assumptions; they are not a reconstruction of historical vintages.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from fx_forecasting.config import INGESTED_DIR, PROJECT_ROOT
from fx_forecasting.data.arrangements import build_arrangement_features
from fx_forecasting.data.currency_context import (
    compact_correlations, correlation_regime_flags, rolling_pair_correlations,
)
from fx_forecasting.data.neural_dataset import (
    build_neural_dataset, eligibility_tables, frozen_groups, save_neural_dataset,
)
from fx_forecasting.data.panel import (
    FeaturePanel, GLOBAL_FEATURES, LOCAL_FEATURES, OPTIONAL_LOCAL,
    _long, _source, build_feature_panel, build_policy_divergence,
)
from fx_forecasting.models.currency_clustering import compare_clusterings

DEFAULT_SETTINGS = PROJECT_ROOT / "config/forecast_dataset.json"
DEFAULT_REGISTRY = PROJECT_ROOT / "config/currency_arrangement_events.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/forecast_dataset_v1"
CORRELATIONS = ("corr_eur", "corr_cny", "corr_peers")
POLICY_LOCAL = ("domestic_policy_change_1m", "rate_diff_change_3m")
POLICY_GLOBAL = ("us_policy_change_1m",)


@dataclass
class ForecastPanel:
    panel: FeaturePanel
    groups: dict
    blocks: dict
    dictionary: pd.DataFrame
    thresholds: pd.DataFrame
    announcement_provenance: pd.DataFrame
    announcements: pd.DataFrame
    source_monthly: pd.DataFrame
    peer_counts: pd.DataFrame


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_monthly_panel(panel: FeaturePanel, observations: pd.DataFrame) -> pd.DataFrame:
    """Original local levels, launch-masked but retaining observed peg periods.

    Credit stays in its native quarterly source table, never interpolated here.
    NEER IDs use the same broad basket and reference area as configured REER.
    """
    dates, currencies = panel.fx.index, list(panel.fx.columns)
    components = {name: pd.DataFrame(np.nan, index=dates, columns=currencies)
                  for name in ("fx_lcu_per_usd", "neer_index", "reer_index", "policy_rate_pct", "cpi_index")}
    for entry in panel.config["currencies"]:
        mapping = entry["source_series"]
        neer = mapping["reer"].replace("M:R:B:", "M:N:B:") if mapping["reer"] else None
        for name, dataset, source in (
            ("fx_lcu_per_usd", "WS_XRU", mapping["fx"]),
            ("neer_index", "WS_EER", neer), ("reer_index", "WS_EER", mapping["reer"]),
            ("policy_rate_pct", "WS_CBPOL", mapping["policy"]),
            ("cpi_index", "WS_LONG_CPI", mapping["cpi"]),
        ):
            if source is None:
                continue
            values = _source(observations, dataset, source, dates)
            values = values.where(dates >= pd.Period(entry["first_eligible_month"], "M"))
            if name != "policy_rate_pct":
                values = values.where(values.gt(0))
            components[name][entry["currency"]] = values
    return _long(components, dates, currencies)


def _dictionary(settings, local, shared):
    rows = []

    def add(name, scope, block, description, units, timing, source, nature):
        rows.append({"feature": name, "scope": scope, "block": block, "description": description,
                     "units": units, "availability_rule": timing, "source": source,
                     "nature": nature, "optional": name not in (*LOCAL_FEATURES, *GLOBAL_FEATURES)
                     or name in OPTIONAL_LOCAL})

    for h in (1, 3, 12):
        add(f"fx_change_{h}m", "local", "baseline", f"100 times trailing {h}-month log LCU/USD change",
            "percent log change", "Through origin month; contiguous levels required", "BIS WS_XRU", "FX history")
    add("volatility_12m", "local", "baseline", "sqrt(12) times sample standard deviation of 12 monthly FX changes",
        "annualized percent", "Through origin month; 12 contiguous returns", "BIS WS_XRU", "FX history")
    add("reer_gap", "local", "baseline", "100 times log REER minus its preceding 60-month mean log REER",
        "percent log gap", "Reference month t-2", "BIS WS_EER broad real", "Macro context")
    add("rate_diff", "local", "baseline", "Domestic minus US policy-rate level",
        "percentage points", "Reference month t-1; flagged one-month carry allowed", "BIS WS_CBPOL", "Macro context")
    add("inflation_diff", "local", "baseline", "Domestic minus US 12-month log CPI inflation",
        "percentage points", "Reference month t-2; flagged one-month carry allowed", "BIS WS_LONG_CPI", "Macro context")
    add("usd_neer_change", "global", "baseline", "100 times monthly log change in broad US NEER",
        "percent log change", "Reference month t-1", "BIS WS_EER M:N:B:US", "Shared macro context")
    for name, desc, units in (("usd_credit_log_stock", "Natural log of outside-US USD credit stock", "log millions USD"),
                              ("usd_credit_yoy", "100 times four-quarter log change in outside-US USD credit", "percent log change")):
        add(name, "global", "baseline", desc, units, "Origin quarter minus two quarters; no interpolation",
            "BIS WS_GLI Q:USD:3P:N:A:I:B:USD", "Shared macro context")
    add("neer_change_1m", "local", "neer", "100 times monthly log change in domestic broad NEER",
        "percent log change", f"Reference month t-{settings['neer_reference_lag_months']}",
        "BIS WS_EER; nominal counterpart of configured broad REER", "Exchange-rate history")
    for name, desc in (("corr_eur", "Trailing return correlation with EUR"),
                       ("corr_cny", "Trailing return correlation with CNY"),
                       ("corr_peers", "Mean trailing correlation with other fixed training-group members")):
        add(name, "local", "correlation", desc, "correlation [-1,1]",
            f"{settings['correlation_window']} contiguous returns through t; self excluded; peer minimum {settings['minimum_peers']}",
            "BIS WS_XRU; frozen training-fitted peer memberships", "FX history")
        for flag in ("low", "high"):
            add(f"{name}_{flag}", "local", "regime_flags", f"{flag.capitalize()} {name}: training lower/upper quartile",
                "indicator", f"Thresholds fitted through {settings['fit_end']}; not an earlier-origin backtest",
                "BIS WS_XRU; correlation_thresholds.csv", "Training-fitted encoding")
    for name, scope, desc in (("domestic_policy_change_1m", "local", "Domestic monthly policy-rate change"),
                               ("rate_diff_change_3m", "local", "Three-month net change in domestic minus US policy rate"),
                               ("us_policy_change_1m", "global", "US monthly policy-rate change")):
        add(name, scope, "policy", desc, "percentage points", "Reference month t-1; observed levels only; no carries",
            "BIS WS_CBPOL", "Observed policy divergence; not an identified shock")
    descriptions = {
        "announced_basket_reference": ("Last documented announcement specifies a currency-basket reference", "indicator"),
        "announced_usd_daily_band_pct": ("Last documented CNY daily USD-band half-width", "percent each side of daily parity"),
        "announced_eur_band_pct": ("Last documented DKK symmetric EUR-band half-width", "percent each side of central parity"),
        "announced_eur_floor_active": ("Last documented announcement introduces/discontinues a one-sided EUR floor", "indicator"),
        "announced_eur_floor_level": ("Announced minimum local currency per EUR; cleared on public termination", "LCU per EUR"),
        "months_since_recorded_announcement": ("Age of latest available announcement in the selected registry", "months"),
        "recorded_announcement_recent": ("Latest selected-registry announcement falls in the configured trailing window", "indicator"),
    }
    descriptions.update({name: (definition["description"], definition["units"])
                         for name, definition in settings.get("additional_arrangement_features", {}).items()})
    for name, (desc, unit) in descriptions.items():
        add(name, "local", "arrangement", desc, unit,
            f"Public month + {settings['announcement_delay_months']}m; state also waits for effect; recency {settings['announcement_recent_months']}m",
            "currency_arrangement_events.json; selected records only; absence is unknown", "Selected public assertions; incomplete coverage")
    result = pd.DataFrame(rows)
    expected = [("local", name) for name in local] + [("global", name) for name in shared]
    if set(zip(result.scope, result.feature)) != set(expected) or result.feature.duplicated().any():
        raise ValueError("Feature dictionary does not match the exported schema")
    return result.set_index("feature").loc[[*local, *shared]].reset_index()


def assemble_forecast_panel(panel: FeaturePanel, observations: pd.DataFrame, memberships: pd.DataFrame,
                            registry: dict, settings: dict) -> ForecastPanel:
    """Join measured features without changing the baseline target/sample rules."""
    dates, currencies = panel.fx.index, sorted(panel.fx.columns)
    members = memberships.loc[memberships.method.eq(settings["peer_method"])
                              & memberships.k.eq(settings["peer_k"])].copy()
    if members.currency.duplicated().any() or set(members.currency) != set(currencies):
        raise ValueError("Peer memberships must contain the exact currency axis once")
    peers = members.set_index("currency").cluster.to_dict()
    pairs = rolling_pair_correlations(panel.fx, windows=(settings["correlation_window"],),
                                      return_views=(settings["return_view"],))
    correlations, peer_counts = compact_correlations(
        pairs, currencies, peers, window=settings["correlation_window"],
        return_view=settings["return_view"], minimum_peers=settings["minimum_peers"])
    flags, thresholds = correlation_regime_flags(correlations, fit_end=settings["fit_end"],
                                                 minimum_months=settings["minimum_threshold_months"])
    policy_local, policy_global = build_policy_divergence(panel, observations)
    original = source_monthly_panel(panel, observations)
    neer = original.neer_index.unstack("currency")
    lag = settings["neer_reference_lag_months"]
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
        raise ValueError("NEER reference lag must be a nonnegative integer")
    neer_change = _long({"neer_change_1m": (100*np.log(neer).diff()).shift(lag)}, dates, currencies)
    announcements = build_arrangement_features(
        dates, currencies, registry, settings["arrangement_feature_updates"],
        delay_months=settings["announcement_delay_months"], recent_months=settings["announcement_recent_months"],
        extra_state_features=tuple(settings.get("additional_arrangement_features", {})))
    local = panel.local.join(neer_change).join(correlations).join(policy_local).join(flags).join(announcements.values)
    shared = panel.global_features.join(policy_global)
    provenance = panel.provenance.copy()
    provenance["neer_reference_period"] = (local.index.get_level_values("period")-lag).astype(str)
    provenance["neer_source"] = local.index.get_level_values("currency").map({
        e["currency"]: e["source_series"]["reer"].replace("M:R:B:", "M:N:B:")
        for e in panel.config["currencies"]})
    blocks = {"baseline": {"local": list(LOCAL_FEATURES), "global": list(GLOBAL_FEATURES)},
              "neer": {"local": ["neer_change_1m"], "global": []},
              "correlation": {"local": list(CORRELATIONS), "global": []},
              "policy": {"local": list(POLICY_LOCAL), "global": list(POLICY_GLOBAL)},
              "regime_flags": {"local": list(flags), "global": []},
              "arrangement": {"local": list(announcements.values), "global": []}}
    expanded = replace(panel, local=local, global_features=shared, provenance=provenance)
    return ForecastPanel(expanded, frozen_groups(members, currencies), blocks,
                         _dictionary(settings, local.columns, shared.columns), thresholds,
                         announcements.provenance, announcements.events, original, peer_counts)


def monthly_targets(fx: pd.DataFrame, horizons: tuple[int, ...], fit_end: str, validation_end: str) -> pd.DataFrame:
    """Persist only contiguous, split-mature outcomes; endpoints stay explicit."""
    dates, currencies = fx.index, list(fx.columns)
    index = pd.MultiIndex.from_product([dates, currencies], names=["period", "currency"])
    cutoffs = pd.PeriodIndex([pd.Period(fit_end, "M") if d <= pd.Period(fit_end, "M")
                             else pd.Period(validation_end, "M") if d <= pd.Period(validation_end, "M")
                             else dates.max() for d in dates], freq="M")
    result = pd.DataFrame(index=index)
    logs = np.log(fx.where(np.isfinite(fx) & fx.gt(0)))
    for h in horizons:
        observed = logs.notna().rolling(h+1, min_periods=h+1).sum().shift(-h).eq(h+1)
        observed &= np.asarray(dates+h <= cutoffs)[:, None]
        values = (100*(logs.shift(-h)-logs)).where(observed)
        result[f"target_{h}m"] = values.to_numpy().reshape(-1)
        result[f"target_{h}m__observed"] = observed.to_numpy().reshape(-1)
        result[f"target_{h}m__endpoint"] = np.repeat((dates+h).astype(str), len(currencies))
    return result


def build_forecast_dataset(*, output_dir: Path = DEFAULT_OUTPUT, settings_path: Path = DEFAULT_SETTINGS,
                            registry_path: Path = DEFAULT_REGISTRY, ingested_dir: Path = INGESTED_DIR,
                            sample_path: Path = PROJECT_ROOT / "config/research_sample.json",
                            regime_dir: Path = PROJECT_ROOT / "data/raw/regimes") -> dict:
    """Rebuild the complete v1 bundle from local, hashed sources in one command."""
    output_dir, ingested_dir = Path(output_dir), Path(ingested_dir)
    for protected in (ingested_dir, PROJECT_ROOT/"data/raw"):
        if output_dir.resolve() == protected.resolve() or protected.resolve() in output_dir.resolve().parents:
            raise ValueError("Dataset outputs must be outside raw and ingested source directories")
    settings = json.loads(Path(settings_path).read_text())
    if settings["schema_version"] != 1 or settings["return_view"] not in ("raw", "median_adjusted"):
        raise ValueError("Unsupported forecasting dataset settings")
    registry = json.loads(Path(registry_path).read_text())
    obs_path = ingested_dir/"observations.parquet"
    observations = pd.read_parquet(obs_path)
    print("Building canonical panel and frozen training memberships...", flush=True)
    panel = build_feature_panel(observations=observations, sample_path=sample_path)
    comparison = compare_clusterings(panel.fx, fit_start=settings["fit_start"], fit_end=settings["fit_end"],
                                     k_values=(settings["peer_k"],), bootstrap_reps=0,
                                     seed=settings["seed"], include_dtw=False)
    memberships = comparison.memberships.loc[comparison.memberships.method.eq(settings["peer_method"])].copy()
    print("Joining NEER, correlations, policy changes and dated public assertions...", flush=True)
    assembled = assemble_forecast_panel(panel, observations, memberships, registry, settings)
    expanded = assembled.panel
    local, shared = tuple(expanded.local), tuple(expanded.global_features)
    optional_local = tuple(name for name in local if name not in LOCAL_FEATURES or name in OPTIONAL_LOCAL)
    optional_global = tuple(name for name in shared if name not in GLOBAL_FEATURES)
    dataset = build_neural_dataset(
        expanded, assembled.groups, lookback=settings["lookback"], horizons=tuple(settings["horizons"]),
        fit_end=settings["fit_end"], validation_end=settings["validation_end"],
        local_features=local, global_features=shared, optional_local=optional_local, optional_global=optional_global)
    limitations = [
        "Revised BIS history and assumed reference lags; not historical real-time vintages",
        "Existing retrospective peg exclusions retained for forecasting; source-level view retains observed pegs",
        "Frozen groups and correlation thresholds use training data through fit_end; no earlier-origin out-of-sample claim",
        "Selected announcement coverage is incomplete; carried assertions may be stale; consult the registry and country audit",
        "An unknown assertion is never a negative regime classification; recency concerns the selected registry only",
        "Intervention, IMF/debt, politics and the unrecovered 35-feature study are not implemented inputs",
        "Dataset construction does not establish a forecasting improvement",
    ]
    source_paths = {"observations.parquet": obs_path, "research_sample.json": Path(sample_path),
                    "forecast_dataset.json": Path(settings_path), "currency_arrangement_events.json": Path(registry_path)}
    if settings.get("descriptive_regime_history", False):
        regime_dir = Path(regime_dir)
        if output_dir.resolve() == regime_dir.resolve() or regime_dir.resolve() in output_dir.resolve().parents:
            raise ValueError("Dataset outputs must be outside the regime source directory")
        source_paths.update({f"regimes/{name}": regime_dir/name for name in (
            "irr_regimes_2021_stable.xlsx", "irr_anchors_2021_stable.xlsx",
            "irr_regimes_2026_beta.xlsx", "irr_anchors_2026_beta.xlsx", "download_manifest.json")})
        source_paths.update({"regime_sources.json": PROJECT_ROOT/"config/regime_sources.json",
                             "prior_arrangements.json": DEFAULT_REGISTRY,
                             "prior_dataset_settings.json": DEFAULT_SETTINGS})
    for name in ("series.parquet", "manifest.json"):
        if (ingested_dir/name).is_file():
            source_paths[f"ingested/{name}"] = ingested_dir/name
    source_hashes = {name: _hash(path) for name, path in source_paths.items()}
    dataset.metadata.update({"dataset_version": settings["dataset_version"], "feature_blocks": assembled.blocks,
                             "baseline_features": assembled.blocks["baseline"], "source_sha256": source_hashes,
                             "limitations": limitations, "feature_timing": panel.config["macro_availability"],
                             "grouping": {"method": settings["peer_method"], "k": settings["peer_k"],
                                          "fit_start": settings["fit_start"], "fit_end": settings["fit_end"]}})
    for definition in dataset.groups.values():
        definition.update({"fit_start": settings["fit_start"], "fit_end": settings["fit_end"], "frozen_after_fit": True})
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Exporting monthly panel, masks, targets, sequence tensors and documentation...", flush=True)
    produced = save_neural_dataset(dataset, output_dir)

    def parquet(name, frame):
        frame.to_parquet(output_dir/name)
        produced.append(name)

    def csv(name, frame):
        frame.to_csv(output_dir/name, index=False)
        produced.append(name)

    targets = monthly_targets(panel.fx, tuple(settings["horizons"]), settings["fit_end"], settings["validation_end"])
    flat = expanded.local.copy()
    dates = flat.index.get_level_values("period")
    for feature in shared:
        flat[feature] = expanded.global_features[feature].reindex(dates).to_numpy()
    for feature in (*local, *shared):
        flat[f"{feature}__observed"] = flat[feature].notna()
    flat = flat.join(targets)
    flat["split"] = np.where(dates <= pd.Period(settings["fit_end"], "M"), "train",
                              np.where(dates <= pd.Period(settings["validation_end"], "M"), "validation", "test"))
    parquet("panel.parquet", flat)
    csv("panel.csv", flat.reset_index())
    for name, table in (("monthly_local.parquet", expanded.local), ("monthly_global.parquet", expanded.global_features),
                        ("monthly_targets.parquet", targets), ("source_monthly_local.parquet", assembled.source_monthly),
                        ("local_provenance.parquet", expanded.provenance), ("global_provenance.parquet", expanded.global_provenance),
                        ("announcement_provenance.parquet", assembled.announcement_provenance),
                        ("peer_counts.parquet", assembled.peer_counts)):
        parquet(name, table)
    source_global = pd.DataFrame({
        name: _source(observations, dataset_name, source, panel.fx.index)
        for name, dataset_name, source in (("us_policy_rate_pct", "WS_CBPOL", "M:US"),
                                           ("us_cpi_index", "WS_LONG_CPI", "M:US:628"),
                                           ("usd_neer_index", "WS_EER", "M:N:B:US"))})
    source_global.index.name = "period"
    parquet("source_monthly_global.parquet", source_global)
    # Original selected credit series retain their native quarterly dates/units.
    parquet("source_quarterly_credit.parquet", observations.loc[observations.dataset.eq("WS_GLI")].copy())
    csv("feature_dictionary.csv", assembled.dictionary)
    csv("memberships.csv", memberships)
    csv("correlation_thresholds.csv", assembled.thresholds)
    csv("currency_metadata.csv", panel.metadata.reset_index())
    events = assembled.announcements.copy()
    events["feature_updates"] = events.feature_updates.map(lambda x: json.dumps(x, sort_keys=True))
    csv("announcement_registry.csv", events)
    details, counts = eligibility_tables(dataset)
    parquet("eligibility.parquet", details)
    csv("sequence_counts.csv", counts)
    coverage = []
    for scope, frame in (("local", expanded.local), ("global", expanded.global_features)):
        p = frame.index.get_level_values("period")
        split = np.where(p <= pd.Period(settings["fit_end"], "M"), "train",
                         np.where(p <= pd.Period(settings["validation_end"], "M"), "validation", "test"))
        for part in ("train", "validation", "test"):
            for feature in frame:
                selected = frame.loc[split == part, feature]
                coverage.append({"scope": scope, "split": part, "feature": feature, "cells": len(selected),
                                 "observed_cells": int(selected.notna().sum()), "observed_fraction": float(selected.notna().mean())})
    csv("feature_coverage.csv", pd.DataFrame(coverage))
    country_coverage = expanded.local.notna().astype(int)
    country_coverage["split"] = flat["split"]
    country_coverage = country_coverage.groupby(["currency", "split"]).agg(["sum", "count"])
    country_rows = []
    for (currency, split), row in country_coverage.iterrows():
        for feature in local:
            observed, cells = int(row[(feature, "sum")]), int(row[(feature, "count")])
            country_rows.append({"currency": currency, "split": split, "feature": feature,
                                 "observed_cells": observed, "cells": cells, "observed_fraction": observed/cells})
    csv("feature_coverage_by_currency.csv", pd.DataFrame(country_rows))
    if settings.get("descriptive_regime_history", False):
        from fx_forecasting.data.regime_history import build_policy_audit
        prior_registry = json.loads(DEFAULT_REGISTRY.read_text())
        prior_settings = json.loads(DEFAULT_SETTINGS.read_text())
        print("Auditing all currencies against both pinned IRR histories and the prior policy encoding...", flush=True)
        tables, regime_metadata = build_policy_audit(
            observations=observations, sample=panel.config, forecast_fx=panel.fx,
            registry=registry, updates=settings["arrangement_feature_updates"],
            extra_features=tuple(settings.get("additional_arrangement_features", {})),
            original_registry=prior_registry, original_updates=prior_settings["arrangement_feature_updates"],
            raw_dir=regime_dir, delay_months=settings["announcement_delay_months"],
            recent_months=settings["announcement_recent_months"])
        for name, table in tables.items():
            if name.endswith(".parquet"):
                parquet(name, table)
            else:
                csv(name, table)
        (output_dir/"regime_history_metadata.json").write_text(json.dumps(regime_metadata, indent=2)+"\n")
        produced.append("regime_history_metadata.json")
        dataset.metadata["descriptive_policy_history"] = {
            "excluded_from_model_inputs": True, "retrospective_source": "IRR stable 2021 and beta 2026",
            "endpoints": {"stable": "2019-12", "beta": "2025-12"},
            "coverage_exceptions": {"EUR": "currency union reference, not assigned another country's regime",
                                    "TWD": "absent from IRR; dated CBC assertion stored separately"}}
        limitations.append("IRR data are retrospective descriptive tables, excluded from predictors; no 2026 extension or euro-area/Taiwan proxy")
        # Metadata gains the descriptive-data boundary after the numerical export.
        (output_dir/"dataset_metadata.json").write_text(json.dumps(dataset.metadata, indent=2)+"\n")
    # These are build-time invariants, rather than claims about predictive value.
    keys = ["method", "k", "cluster", "horizon", "split"]
    baseline_counts = counts.loc[counts.view.eq("macro")].set_index(keys).usable_origins.sort_index()
    context_counts = counts.loc[counts.view.eq("context")].set_index(keys).usable_origins.sort_index()
    pd.testing.assert_series_equal(baseline_counts, context_counts)
    for feature in assembled.blocks["arrangement"]["local"]:
        known = expanded.local[feature].notna()
        available = assembled.announcement_provenance.loc[known, f"{feature}__available_month"]
        if not (available <= expanded.local.index.get_level_values("period")[known].astype(str)).all():
            raise ValueError("Announcement available after its feature origin")
    for j, h in enumerate(settings["horizons"]):
        ordered = targets[f"target_{h}m"].unstack("currency").loc[dataset.arrays["origins"]]
        np.testing.assert_array_equal(ordered.notna().to_numpy(), dataset.arrays["Y_mask"][..., j])
        np.testing.assert_allclose(ordered.fillna(0).to_numpy(), dataset.arrays["Y"][..., j], rtol=1e-6, atol=1e-6)
    validation = {"unique_monthly_index": bool(flat.index.is_unique),
                  "complete_currency_month_grid": len(flat) == len(panel.fx)*len(panel.fx.columns),
                  "baseline_context_eligibility_identical": True, "public_dates_at_or_before_origins": True,
                  "monthly_and_neural_targets_identical": True,
                  "finite_numeric_tensors": all(np.isfinite(dataset.arrays[n]).all() for n in ("X_local", "X_global", "Y")),
                  "predictor_count": len(local)+len(shared), "monthly_rows": len(flat)}
    (output_dir/"validation.json").write_text(json.dumps(validation, indent=2)+"\n")
    (output_dir/"settings.json").write_text(json.dumps(settings, indent=2)+"\n")
    (output_dir/"arrangement_sources.json").write_text(json.dumps(registry, indent=2)+"\n")
    (output_dir/"research_sample.json").write_text(json.dumps(panel.config, indent=2)+"\n")
    (output_dir/"feature_dictionary.json").write_text(assembled.dictionary.to_json(orient="records", indent=2)+"\n")
    readme = (
        f"# FX forecasting dataset {settings['dataset_version']}\n\n"
        f"{len(panel.fx.columns)} currencies, {panel.fx.index.min()}–{panel.fx.index.max()}, "
        f"{len(flat):,} currency-month rows. {len(local)} local and {len(shared)} shared predictors.\n\n"
        "`panel.csv` / `panel.parquet`: unscaled predictors, observation flags, split-mature targets and splits. "
        "Targets are separate from the predictor lists in `feature_dictionary.csv`. Missing values remain missing.\n\n"
        "`dataset.npz`, `dataset_metadata.json`, `groups.json`: 12-month sequences, fixed currency channels, "
        "training-only preprocessing, availability/carry/target masks. "
        "Use `load_cluster_dataset(path, feature_view='context', method='all', k=1)` for all inputs; "
        "`feature_view='macro'` selects the original baseline. Extra context is optional and does not change "
        "complete-input eligibility. Supply the masks to your model.\n\n"
        "`source_monthly_local.parquet` retains source levels and peg observations on the currency roster; "
        "`source_monthly_global.parquet` retains US policy, CPI and NEER levels; "
        "`source_quarterly_credit.parquet` retains original native-quarter observations. Neither is a model input table.\n\n"
        f"Training ends {settings['fit_end']}; validation ends {settings['validation_end']}. "
        "Targets crossing split cutoffs are unavailable. Fixed groups and thresholds are descriptive within training.\n\n"
        "The announcement block stores last documented assertions. Recency is measured within the selected registry; "
        "it does not mean that no other announcement occurred. The provenance table records the governing event for "
        "each field, including explicit clearing of a terminated floor. No historical termination is attached to its introduction.\n\n"
        "## Limits\n\n" + "\n".join(f"- {item}" for item in limitations) + "\n\n"
        "Reproduce: `.venv/bin/python scripts/build_forecast_dataset.py`. Source and output hashes are in `manifest.json`.\n"
    )
    if settings.get("descriptive_regime_history", False):
        readme += ("\n## Policy audit\n\n`currency_policy_audit.csv` reviews all 39 forecast currencies and AED/HKD/SAR. "
                   "`descriptive_policy_panel.parquet` joins their raw FX, sample-mask status, public assertions and "
                   "the beta IRR history. `descriptive_regime_history.parquet` preserves both releases; "
                   "`historical_policy_episodes.csv` lists every observed classification/anchor episode. "
                   "IRR labels are not model features. They may use later information, stop at each release's endpoint, "
                   "and remain unknown for EUR/TWD rather than borrowing another country's history. "
                   "The three excluded USD links remain outside the neural currency axis.\n")
    (output_dir/"README.md").write_text(readme)
    produced += ["settings.json", "arrangement_sources.json", "research_sample.json", "feature_dictionary.json", "validation.json", "README.md"]
    code_paths = [Path(__file__), PROJECT_ROOT/"scripts/build_forecast_dataset.py"] + [
        PROJECT_ROOT/"src/fx_forecasting"/name for name in (
            "data/arrangements.py", "data/panel.py", "data/currency_context.py", "data/neural_dataset.py",
            "data/rolling_features.py", "models/currency_clustering.py", "models/rolling_kmeans.py")]
    if settings.get("descriptive_regime_history", False):
        code_paths += [PROJECT_ROOT/"src/fx_forecasting/data/regime_history.py",
                       PROJECT_ROOT/"scripts/build_currency_policy_dataset.py", PROJECT_ROOT/"scripts/download_regime_data.py"]
    manifest = {"schema_version": 1, "dataset_version": settings["dataset_version"],
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
                "currencies": sorted(panel.fx.columns), "months": len(panel.fx), "monthly_rows": len(flat),
                "local_features": list(local), "global_features": list(shared), "feature_blocks": assembled.blocks,
                "array_shapes": {name: list(value.shape) for name, value in dataset.arrays.items()},
                "source_sha256": source_hashes,
                "implementation_sha256": {str(p.relative_to(PROJECT_ROOT)): _hash(p) for p in code_paths},
                "versions": {"python": platform.python_version(), **{name: importlib.metadata.version(name)
                             for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")
                             + (("openpyxl",) if settings.get("descriptive_regime_history", False) else ())}},
                "limitations": limitations, "outputs": {name: _hash(output_dir/name) for name in sorted(produced)}}
    (output_dir/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest
