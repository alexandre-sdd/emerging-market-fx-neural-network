"""Public-date joins, target maturity and model-ready context integration."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from fx_forecasting.config import PROJECT_ROOT
from fx_forecasting.data.arrangements import build_arrangement_features
from fx_forecasting.data.forecast_dataset import (
    assemble_forecast_panel, build_forecast_dataset, monthly_targets,
)
from fx_forecasting.data.neural_dataset import (
    build_neural_dataset, load_cluster_dataset, save_neural_dataset, select_cluster_dataset,
)
from fx_forecasting.data.panel import GLOBAL_FEATURES, LOCAL_FEATURES, OPTIONAL_LOCAL, build_feature_panel
from test_neural_dataset import neural_sources


@pytest.fixture
def registry():
    return json.loads((PROJECT_ROOT/"config/currency_arrangement_events.json").read_text())


@pytest.fixture
def settings():
    return json.loads((PROJECT_ROOT/"config/forecast_dataset.json").read_text())


def test_arrangements_wait_for_public_and_effective_dates_and_do_not_backdate_end(registry, settings):
    dates = pd.period_range("1998-01", "2020-12", freq="M")
    result = build_arrangement_features(dates, ["CHF", "CNY", "DKK", "EUR"], registry,
                                        settings["arrangement_feature_updates"])
    chf = result.values.xs("CHF", level="currency")
    assert chf.loc[:"2011-08"].isna().all().all()
    assert chf.loc["2011-09":"2014-12", "announced_eur_floor_active"].eq(1).all()
    assert chf.loc["2015-01":, "announced_eur_floor_active"].eq(0).all()
    assert chf.loc["2015-01":, "announced_eur_floor_level"].isna().all()
    assert chf.loc["2011-09", "months_since_recorded_announcement"] == 0
    assert chf.loc["2011-09":"2011-11", "recorded_announcement_recent"].eq(1).all()
    assert chf.loc["2011-12", "recorded_announcement_recent"] == 0
    dkk = result.values.xs("DKK", level="currency")
    assert dkk.loc["1998-12", "recorded_announcement_recent"] == 1
    assert np.isnan(dkk.loc["1998-12", "announced_eur_band_pct"])
    assert dkk.loc["1999-01", "announced_eur_band_pct"] == 2.25
    assert result.values.xs("EUR", level="currency").isna().all().all()
    provenance = result.provenance.xs("CHF", level="currency")
    assert provenance.loc["2014-12", "announced_eur_floor_active__event_id"] == "chf_2011_eur_floor"
    assert provenance.loc["2015-01", "announced_eur_floor_level__event_id"] == "chf_2015_floor_discontinued"
    for feature in result.values:
        known = result.values[feature].notna()
        assert (result.provenance.loc[known, f"{feature}__available_month"]
                <= result.values.index.get_level_values("period")[known].astype(str)).all()


def test_delayed_or_future_disclosure_never_changes_earlier_values(registry, settings):
    dates = pd.period_range("2010-01", "2020-12", freq="M")
    updates = settings["arrangement_feature_updates"]
    original = build_arrangement_features(dates, ["CHF"], registry, updates)
    delayed = build_arrangement_features(dates, ["CHF"], registry, updates, delay_months=1)
    chf = delayed.values.xs("CHF", level="currency")
    assert chf.loc["2015-01", "announced_eur_floor_active"] == 1
    assert chf.loc["2015-02", "announced_eur_floor_active"] == 0
    changed = deepcopy(registry)
    next(event for event in changed["events"] if event["id"] == "chf_2015_floor_discontinued")["public_date"] = "2016-03-01"
    later = build_arrangement_features(dates, ["CHF"], changed, updates)
    pd.testing.assert_frame_equal(original.values.loc[:"2014-12"], later.values.loc[:"2014-12"])
    assert later.values.loc[(pd.Period("2016-02", "M"), "CHF"), "announced_eur_floor_active"] == 1


def test_registry_validation_rejects_undated_unsourced_and_unmatched_updates(registry, settings):
    dates = pd.period_range("2010-01", "2020-01", freq="M")
    invalid = deepcopy(registry)
    invalid["events"][0]["public_date"] = None
    with pytest.raises(ValueError, match="verified source"):
        build_arrangement_features(dates, ["CNY"], invalid, settings["arrangement_feature_updates"])
    with pytest.raises(ValueError, match="match unique"):
        build_arrangement_features(dates, ["CNY"], registry, {})


@pytest.fixture
def dataset_sources(neural_sources, tmp_path):
    _, _, observations, path, _ = neural_sources
    cfg = json.loads(path.read_text())
    entries = cfg["currencies"]
    for entry, currency in zip(entries, ("EUR", "CNY", "CHF")):
        entry["currency"] = currency
    additions = []
    rng = np.random.default_rng(106)
    for area, currency in (("DD", "DKK"), ("EE", "MYR")):
        entry = deepcopy(entries[0])
        entry.update({"area": area, "currency": currency, "economy": currency})
        for component, source in list(entry["source_series"].items()):
            new_source = source.replace(":AA", f":{area}")
            copies = observations.loc[observations.series_id.eq(source)].copy()
            copies["series_id"] = new_source
            if component == "fx":
                copies["value"] *= np.exp(rng.normal(0, .01, len(copies)).cumsum())
            additions.append(copies)
            entry["source_series"][component] = new_source
        entries.append(entry)
    observations = pd.concat([observations, *additions], ignore_index=True)
    nominal = observations.loc[observations.dataset.eq("WS_EER") & observations.series_id.str.startswith("M:R:B:")].copy()
    nominal["series_id"] = nominal.series_id.str.replace("M:R:B:", "M:N:B:", regex=False)
    observations = pd.concat([observations, nominal], ignore_index=True)
    cfg["excluded_month_intervals"] = [{"area": "AA", "start": "2016-01", "end": "2016-03"}]
    path.write_text(json.dumps(cfg))
    panel = build_feature_panel(observations=observations, sample_path=path)
    members = pd.DataFrame({"currency": sorted(panel.fx), "cluster": [0, 0, 0, 1, 1],
                            "method": "adjusted_average", "k": 2})
    return panel, observations, path, members


def assemble(dataset_sources, registry, settings):
    panel, observations, _, members = dataset_sources
    settings = {**settings, "peer_k": 2, "minimum_peers": 1}
    return assemble_forecast_panel(panel, observations, members, registry, settings)


def expanded_neural(assembled):
    panel = assembled.panel
    result = build_neural_dataset(
        panel, assembled.groups, local_features=tuple(panel.local), global_features=tuple(panel.global_features),
        optional_local=tuple(x for x in panel.local if x not in LOCAL_FEATURES or x in OPTIONAL_LOCAL),
        optional_global=("us_policy_change_1m",))
    result.metadata["baseline_features"] = {"local": list(LOCAL_FEATURES), "global": list(GLOBAL_FEATURES)}
    return result


def test_expansion_preserves_original_inputs_adds_lagged_neer_and_keeps_peg_source(dataset_sources, registry, settings):
    assembled = assemble(dataset_sources, registry, settings)
    panel = dataset_sources[0]
    pd.testing.assert_frame_equal(assembled.panel.local[list(LOCAL_FEATURES)], panel.local)
    assert len(assembled.panel.local.columns) == 26
    assert len(assembled.panel.global_features.columns) == 4
    assert len(assembled.dictionary) == 30
    assert assembled.dictionary.feature.is_unique
    original = assembled.source_monthly.xs("EUR", level="currency")
    assert original.loc["2016-01":"2016-03", "fx_lcu_per_usd"].notna().all()
    assert panel.fx.loc["2016-01":"2016-03", "EUR"].isna().all()
    expected = 100*np.log(original.neer_index).diff().shift(1)
    pd.testing.assert_series_equal(assembled.panel.local.xs("EUR", level="currency").neer_change_1m,
                                   expected, check_names=False)


def test_context_loader_keeps_baseline_origins_targets_and_masks_and_handles_no_credit(dataset_sources, registry, settings, tmp_path):
    assembled = assemble(dataset_sources, registry, settings)
    dataset = expanded_neural(assembled)
    baseline = select_cluster_dataset(dataset, method="all", k=1, feature_view="macro", horizon=3)
    context = select_cluster_dataset(dataset, method="all", k=1, feature_view="context", horizon=3)
    np.testing.assert_array_equal(baseline.origins, context.origins)
    np.testing.assert_array_equal(baseline.Y, context.Y)
    np.testing.assert_array_equal(baseline.Y_mask, context.Y_mask)
    assert context.X_local.shape[-1] == 26
    assert context.X_global.shape[-1] == 4
    assert baseline.X_local.shape[-1] == 7
    assert baseline.X_global.shape[-1] == 3
    no_credit = select_cluster_dataset(dataset, method="all", k=1, feature_view="context", with_credit=False)
    assert no_credit.global_features == ("usd_neer_change", "us_policy_change_1m")
    eur = context.currencies.index("EUR")
    floor = context.local_features.index("announced_eur_floor_active")
    assert not context.X_local_mask[:, :, eur, floor].any()
    assert np.isfinite(context.X_local).all()
    save_neural_dataset(dataset, tmp_path)
    loaded = load_cluster_dataset(tmp_path, method="all", k=1, feature_view="context", horizon=3)
    np.testing.assert_array_equal(loaded.X_local, context.X_local)


def test_future_sources_leave_training_features_thresholds_transforms_and_targets_unchanged(dataset_sources, registry, settings):
    panel, observations, path, members = dataset_sources
    original = assemble(dataset_sources, registry, settings)
    changed = observations.copy()
    after = np.array([pd.Period(row.period, row.frequency).asfreq("M", "end") > pd.Period("2019-12", "M")
                      for row in changed.itertuples()])
    changed.loc[after, "value"] *= 1.5
    future_panel = build_feature_panel(observations=changed, sample_path=path)
    altered = assemble((future_panel, changed, path, members), registry, settings)
    pd.testing.assert_frame_equal(original.panel.local.loc[:"2019-12"], altered.panel.local.loc[:"2019-12"])
    pd.testing.assert_frame_equal(original.thresholds, altered.thresholds)
    a, b = expanded_neural(original), expanded_neural(altered)
    train = a.arrays["split"] == "train"
    for field in ("X_local", "X_global", "X_local_mask", "X_global_mask", "Y", "Y_mask"):
        np.testing.assert_array_equal(a.arrays[field][train], b.arrays[field][train])
    assert a.metadata["preprocessing"] == b.metadata["preprocessing"]


def test_monthly_labels_match_neural_labels_and_never_cross_split_cutoffs(dataset_sources, registry, settings):
    assembled = assemble(dataset_sources, registry, settings)
    data = expanded_neural(assembled)
    targets = monthly_targets(assembled.panel.fx, (1, 3, 12), "2019-12", "2022-12")
    for j, h in enumerate((1, 3, 12)):
        ordered = targets[f"target_{h}m"].unstack("currency").loc[data.arrays["origins"]]
        np.testing.assert_array_equal(ordered.notna(), data.arrays["Y_mask"][..., j])
        np.testing.assert_allclose(ordered.fillna(0), data.arrays["Y"][..., j], rtol=1e-6, atol=1e-6)
    assert targets.loc[(pd.Period("2019-11", "M"), "DKK"), "target_3m__observed"] == False


def test_complete_build_exports_reproducible_hashed_bundle(dataset_sources, settings, tmp_path):
    _, observations, path, _ = dataset_sources
    ingested = tmp_path/"ingested"
    ingested.mkdir()
    observations.to_parquet(ingested/"observations.parquet", index=False)
    settings = {**settings, "peer_k": 2, "minimum_peers": 1, "fit_start": "2017-01"}
    settings_path = tmp_path/"settings.json"
    settings_path.write_text(json.dumps(settings))
    output = tmp_path/"dataset"
    manifest = build_forecast_dataset(output_dir=output, ingested_dir=ingested, sample_path=path,
                                      settings_path=settings_path)
    assert manifest["monthly_rows"] == 200*5
    assert len(manifest["local_features"]) == 26
    for name, expected in manifest["outputs"].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest() == expected
    flat = pd.read_parquet(output/"panel.parquet")
    assert flat.index.is_unique and len(flat) == 1000
    assert not set(manifest["local_features"]) & {"target_1m", "target_3m", "target_12m"}
    counts = pd.read_csv(output/"sequence_counts.csv")
    keys = ["method", "k", "cluster", "horizon", "split"]
    baseline = counts.loc[counts.view.eq("macro")].set_index(keys).usable_origins.sort_index()
    context = counts.loc[counts.view.eq("context")].set_index(keys).usable_origins.sort_index()
    pd.testing.assert_series_equal(baseline, context)
    assert load_cluster_dataset(output, method="all", k=1, feature_view="context").X_local.shape[-1] == 26
