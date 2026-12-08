"""Policy dates, unknowns, source-version differences and descriptive boundaries."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from fx_forecasting.config import PROJECT_ROOT
from fx_forecasting.data.arrangements import build_arrangement_features
from fx_forecasting.data.regime_history import (
    build_policy_audit, build_regime_history, read_irr_anchors, read_irr_regimes,
)


@pytest.fixture
def policy_spec():
    registry = json.loads((PROJECT_ROOT/"config/currency_policy_events.json").read_text())
    settings = json.loads((PROJECT_ROOT/"config/forecast_dataset_v2.json").read_text())
    return registry, settings


def policy_panel(registry, settings, *, delay=0):
    return build_arrangement_features(
        pd.period_range("1994-01", "2026-08", freq="M"),
        ["BAM", "CHF", "CNY", "CZK", "HUF", "MAD", "MKD", "SGD", "TWD", "EUR", "ARS"],
        registry, settings["arrangement_feature_updates"], delay_months=delay,
        extra_state_features=tuple(settings["additional_arrangement_features"]))


def test_czech_floor_is_not_a_swiss_parameter_and_clears_only_on_public_exit(policy_spec):
    result = policy_panel(*policy_spec)
    czk = result.values.xs("CZK", level="currency")
    assert czk.loc[:"2013-10", "announced_eur_floor_active"].isna().all()
    assert czk.loc["2013-11":"2017-03", "announced_eur_floor_active"].eq(1).all()
    assert czk.loc["2013-11":"2017-03", "announced_eur_floor_level"].eq(27).all()
    assert czk.loc["2017-04":, "announced_eur_floor_active"].eq(0).all()
    assert czk.loc["2017-04":, "announced_eur_floor_level"].isna().all()
    assert result.values.loc[(pd.Period("2014-01", "M"), "CHF"), "announced_eur_floor_level"] == 1.2
    delayed = policy_panel(*policy_spec, delay=1).values.xs("CZK", level="currency")
    assert delayed.loc["2017-04", "announced_eur_floor_active"] == 1
    assert delayed.loc["2017-05", "announced_eur_floor_active"] == 0


def test_future_effective_announcement_is_not_applied_when_it_is_published(policy_spec):
    result = policy_panel(*policy_spec)
    huf = result.values.xs("HUF", level="currency")
    assert huf.loc["2001-07"].isna().all()
    assert huf.loc["2001-08":"2001-09", "announced_crawl_active"].eq(1).all()
    assert huf.loc["2001-10":, "announced_crawl_active"].eq(0).all()
    assert huf.loc["2001-10", "months_since_recorded_announcement"] == 2
    assert huf.loc["2001-09", "announced_eur_stability_target"] != 1


def test_policy_snapshots_do_not_backfill_currency_launch_or_regime_inception(policy_spec):
    result = policy_panel(*policy_spec)
    bam = result.values.xs("BAM", level="currency")
    assert bam.loc[:"2018-05", "announced_currency_board"].isna().all()
    assert bam.loc["2018-06":, "announced_currency_board"].eq(1).all()
    twd = result.values.xs("TWD", level="currency")
    assert twd.loc[:"2011-08", "announced_managed_float"].isna().all()
    assert twd.loc["2011-09":, "announced_managed_float"].eq(1).all()
    mkd = result.values.xs("MKD", level="currency")
    assert np.isnan(mkd.loc["2014-04", "announced_eur_stability_target"])
    assert mkd.loc["2014-05", "announced_eur_stability_target"] == 1


def test_basket_weights_band_width_and_slope_are_separate_and_unknowns_stay_unknown(policy_spec):
    data = policy_panel(*policy_spec).values
    mad = data.xs("MAD", level="currency")
    assert np.isnan(mad.loc["2015-03", "announced_basket_eur_weight"])
    assert mad.loc["2015-04", "announced_basket_eur_weight"] == .6
    assert mad.loc["2015-04", "announced_basket_usd_weight"] == .4
    assert mad.loc["2018-01":"2020-02", "announced_basket_band_pct"].eq(2.5).all()
    assert mad.loc["2020-03":, "announced_basket_band_pct"].eq(5).all()
    sgd = data.xs("SGD", level="currency")
    assert sgd[["announced_basket_eur_weight", "announced_basket_band_pct"]].isna().all().all()
    assert sgd.loc["2008-10":"2010-03", "announced_neer_slope_zero"].eq(1).all()
    assert sgd.loc["2010-04", "announced_neer_slope_zero"] == 0
    assert data.xs("EUR", level="currency").isna().all().all()


def test_future_records_cannot_change_earlier_fields_or_provenance(policy_spec):
    registry, settings = policy_spec
    original = policy_panel(registry, settings)
    changed, spec = deepcopy(registry), deepcopy(settings)
    changed["events"].append({"id": "future_floor", "currency": "CZK", "public_date": "2026-07-01",
                               "effective_date": "2026-07-01", "source_urls": ["https://example.test/future"]})
    spec["arrangement_feature_updates"]["future_floor"] = {"announced_eur_floor_active": 1,
                                                            "announced_eur_floor_level": 30}
    revised = policy_panel(changed, spec)
    pd.testing.assert_frame_equal(original.values.loc[:"2025-12"], revised.values.loc[:"2025-12"])
    pd.testing.assert_frame_equal(original.provenance.loc[:"2025-12"], revised.provenance.loc[:"2025-12"])


@pytest.fixture
def tiny_irr(tmp_path):
    """Minimal genuine XLSX schema with release-specific code definitions."""
    raw = tmp_path/"raw"
    raw.mkdir()
    files = {}
    for release in ("2021_stable", "2026_beta"):
        workbook = openpyxl.Workbook()
        fine = workbook.active
        fine.title = "Fine"
        fine.cell(5, 3, "Czech")
        fine.cell(6, 3, "Rep.")
        fine.cell(5, 4, "Hong")
        fine.cell(6, 4, "Kong")
        for i, (date, czk, hkd) in enumerate((("2019M12", 4, 2), ("2025M12", 11, 2)), start=8):
            if release == "2021_stable" and date.startswith("2025"):
                continue
            fine.cell(i, 2, date)
            fine.cell(i, 3, czk)
            fine.cell(i, 4, hkd)
        codebook = workbook.create_sheet("Classification")
        for row, code in enumerate(range(1, 16), start=8):
            codebook.cell(row, 2, code)
            codebook.cell(row, 4, f"{release} definition {code}")
        name = f"irr_regimes_{release}.xlsx"
        workbook.save(raw/name)
        workbook.close()
        files[name] = {"sha256": hashlib.sha256((raw/name).read_bytes()).hexdigest()}
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Master"
        sheet.cell(6, 2, "CZE")
        sheet.cell(6, 3, "HKG")
        for i, date in enumerate(("2019M12", "2025M12"), start=11):
            if release == "2021_stable" and date.startswith("2025"):
                continue
            sheet.cell(i, 1, date)
            sheet.cell(i, 2, "EUR")
            sheet.cell(i, 3, "USD")
        name = f"irr_anchors_{release}.xlsx"
        workbook.save(raw/name)
        workbook.close()
        files[name] = {"sha256": hashlib.sha256((raw/name).read_bytes()).hexdigest()}
    (raw/"download_manifest.json").write_text(json.dumps({"files": files}))
    entries = [{"currency": currency, "area": area, "first_eligible_month": "1999-01" if currency == "EUR" else "1994-01",
                "source_series": {"fx": f"M:{area}:{currency}:E"}}
               for currency, area in (("CZK", "CZ"), ("TWD", "TW"), ("EUR", "XM"))]
    sample = {"currencies": entries, "monthly_window": {"start": "1994-01", "end": "2026-08"},
              "excluded_reference_areas": [{"currency": "HKD", "area": "HK"}],
              "excluded_month_intervals": [{"area": "CZ", "start": "2013-01", "end": "2013-01"}]}
    return raw, sample


def test_irr_parser_preserves_versions_unknowns_and_source_endpoints(tiny_irr):
    raw, sample = tiny_irr
    history, episodes, metadata = build_regime_history(raw, sample)
    assert len(history) == 392*4*2
    assert not history.forecast_eligible.any()
    assert history.loc[history.period > pd.Period("2025-12", "M"), "irr_fine_code"].isna().all()
    assert history.loc[history.currency.isin(["EUR", "TWD"]), "irr_fine_code"].isna().all()
    assert set(history.loc[history.currency.eq("EUR"), "mapping_status"]) == {"currency_union_reference_not_national_regime"}
    assert metadata["codebooks"]["2021_stable"]["5"] != metadata["codebooks"]["2026_beta"]["5"]
    assert episodes.months.eq(1).all()  # Calendar gaps never turn into a carried regime.
    anchors = read_irr_anchors(raw/"irr_anchors_2026_beta.xlsx")
    assert anchors.loc["2025-12", "HKG"] == "USD"


def test_irr_rejects_corrupted_inputs_invalid_codes_and_unmapped_countries(tiny_irr):
    raw, sample = tiny_irr
    path = raw/"irr_regimes_2026_beta.xlsx"
    workbook = openpyxl.load_workbook(path)
    workbook["Fine"].cell(8, 3, 16)
    workbook.save(path)
    workbook.close()
    with pytest.raises(ValueError, match="source hash mismatch"):
        build_regime_history(raw, sample)
    with pytest.raises(ValueError, match="Unrecognized regime code"):
        read_irr_regimes(path)


def test_pinned_irr_release_cannot_gain_2026_history_even_with_a_new_hash(tiny_irr):
    raw, sample = tiny_irr
    path = raw/"irr_regimes_2026_beta.xlsx"
    workbook = openpyxl.load_workbook(path)
    workbook["Fine"].cell(9, 2, "2026M1")
    workbook.save(path)
    workbook.close()
    manifest_path = raw/"download_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][path.name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="pinned release endpoint"):
        build_regime_history(raw, sample)


def test_descriptive_audit_retains_excluded_raw_fx_and_does_not_assign_proxy_regimes(tiny_irr, policy_spec):
    raw, sample = tiny_irr
    registry, settings = policy_spec
    dates = pd.period_range(**sample["monthly_window"], freq="M")
    rows = []
    for currency, area in (("CZK", "CZ"), ("TWD", "TW"), ("EUR", "XM"), ("HKD", "HK")):
        rows += [{"dataset": "WS_XRU", "frequency": "M", "series_id": f"M:{area}:{currency}:E",
                  "period": str(d), "value": 2.} for d in dates]
    fx = pd.DataFrame(2., index=dates, columns=["CZK", "TWD", "EUR"])
    fx.loc["2013-01", "CZK"] = np.nan
    fx.loc[:"1998-12", "EUR"] = np.nan
    original = json.loads((PROJECT_ROOT/"config/currency_arrangement_events.json").read_text())
    prior_settings = json.loads((PROJECT_ROOT/"config/forecast_dataset.json").read_text())
    tables, metadata = build_policy_audit(
        observations=pd.DataFrame(rows), sample=sample, forecast_fx=fx, registry=registry,
        updates=settings["arrangement_feature_updates"], extra_features=tuple(settings["additional_arrangement_features"]),
        original_registry=original, original_updates=prior_settings["arrangement_feature_updates"], raw_dir=raw)
    panel = tables["descriptive_policy_panel.parquet"]
    hkd = panel.xs("HKD", level="currency")
    assert hkd.raw_fx_lcu_per_usd.eq(2).all()
    assert not hkd.forecast_fx_observed.any()
    assert hkd.masked_by_forecasting_sample_rule.all()
    assert hkd.loc["2005-05", "announced_usd_peg_active"] == 1
    assert panel.loc[(pd.Period("2013-01", "M"), "CZK"), "raw_fx_lcu_per_usd"] == 2
    assert not panel.loc[(pd.Period("2013-01", "M"), "CZK"), "forecast_fx_observed"]
    twd = panel.xs("TWD", level="currency")
    assert twd.irr_fine_code.isna().all()
    assert twd.loc["2011-09", "announced_managed_float"] == 1
    assert not panel.forecast_eligible.any()
    assert set(metadata["universe"]) == {"CZK", "TWD", "EUR", "HKD"}
