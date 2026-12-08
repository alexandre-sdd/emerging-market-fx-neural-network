"""Pinned IRR histories for descriptive policy coverage, never model inputs.

De facto classifications are retrospective. Country reference dates are not
historical publication dates; these tables are deliberately excluded from the
forecasting feature dictionary and tensors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import openpyxl
import pandas as pd


COUNTRY_MAP = {
    "DZD": ("Algeria", "DZA"), "ARS": ("Argentina", "ARG"),
    "AUD": ("Australia", "AUS"), "BAM": ("Bosnia & Herzegovina", "BIH"),
    "BRL": ("Brazil", "BRA"), "CAD": ("Canada", "CAN"), "CLP": ("Chile", "CHL"),
    "CNY": ("China, PR", "CHN"), "TWD": (None, None), "COP": ("Colombia", "COL"),
    "CZK": ("Czech Rep.", "CZE"), "DKK": ("Denmark", "DNK"), "EUR": (None, None),
    "HUF": ("Hungary", "HUN"), "ISK": ("Iceland", "ISL"), "INR": ("India", "IND"),
    "IDR": ("Indonesia", "IDN"), "ILS": ("Israel", "ISR"), "JPY": ("Japan", "JPN"),
    "KRW": ("Korea", "KOR"), "MYR": ("Malaysia", "MYS"), "MXN": ("Mexico", "MEX"),
    "MAD": ("Morocco", "MAR"), "NZD": ("New Zealand", "NZL"),
    "MKD": ("Macedonia FYR", "MKD"), "NOK": ("Norway", "NOR"),
    "PEN": ("Peru", "PER"), "PHP": ("Philippines", "PHL"), "PLN": ("Poland", "POL"),
    "RON": ("Romania", "ROU"), "RUB": ("Russia", "RUS"), "RSD": ("Serbia, Rep. of", "SRB"),
    "SGD": ("Singapore", "SGP"), "ZAR": ("South Africa", "ZAF"),
    "SEK": ("Sweden", "SWE"), "CHF": ("Switzerland", "CHE"), "THB": ("Thailand", "THA"),
    "TRY": ("Turkey", "TUR"), "GBP": ("United Kingdom", "GBR"),
    "AED": ("UAE", "ARE"), "HKD": ("Hong Kong", "HKG"), "SAR": ("Saudi Arabia", "SAU"),
}
FAMILIES = {
    1: "currency_union_or_no_separate_legal_tender", 2: "announced_peg_or_currency_board",
    3: "announced_narrow_horizontal_band", 4: "de_facto_peg",
    5: "crawl_or_very_narrow_moving_band", 6: "narrow_crawling_or_horizontal_band",
    7: "de_facto_crawling_peg", 8: "de_facto_narrow_crawling_band",
    9: "announced_wider_crawling_band", 10: "de_facto_wider_crawling_band",
    11: "moving_band", 12: "managed_float_or_wide_moving_band", 13: "freely_floating",
    14: "freely_falling", 15: "dual_market_parallel_data_missing",
}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _period(value):
    match = re.fullmatch(r"(\d{4})M(\d{1,2})", str(value).strip())
    return pd.Period(f"{match[1]}-{int(match[2]):02d}", "M") if match else None


def read_irr_regimes(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read named Fine columns; preserve each release's own classification text."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(workbook["Fine"].iter_rows(values_only=True))
        first = [next(rows) for _ in range(7)]
        names = {i: " ".join(str(x).strip() for x in (first[4][i], first[5][i])
                             if x is not None).strip() for i in range(2, len(first[5]))}
        names = {i: name for i, name in names.items() if name}
        if len(set(names.values())) != len(names):
            raise ValueError("Duplicate IRR country headers")
        records, dates = [], []
        for row in rows:
            date = _period(row[1]) if len(row) > 1 else None
            if date is None:
                continue
            dates.append(date)
            values = {}
            for position, name in names.items():
                value = row[position] if position < len(row) else None
                if value is None or str(value).strip().lower() in ("n.a.", "n.a", "na", "", "."):
                    values[name] = np.nan
                else:
                    number = float(value)
                    if not number.is_integer() or int(number) not in FAMILIES:
                        raise ValueError(f"Unrecognized regime code: {value}")
                    values[name] = int(number)
            records.append(values)
        data = pd.DataFrame(records, index=pd.PeriodIndex(dates, freq="M", name="period"))
        if not data.index.is_unique:
            raise ValueError("Duplicate IRR months")
        codebook, current = {}, None
        for row in workbook["Classification"].iter_rows(min_row=8, max_row=25, values_only=True):
            code = row[1] if len(row) > 1 else None
            label = str(row[3]).strip() if len(row) > 3 and row[3] is not None else ""
            if isinstance(code, (int, float)) and int(code) in FAMILIES:
                current = str(int(code))
                codebook[current] = label
            elif current and label:
                codebook[current] += " " + label
        if set(codebook) != {str(k) for k in FAMILIES}:
            raise ValueError("Incomplete IRR codebook")
        return data, codebook
    finally:
        workbook.close()


def read_irr_anchors(path: Path) -> pd.DataFrame:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(workbook["Master"].iter_rows(values_only=True))
        first = [next(rows) for _ in range(10)]
        names = {i: str(name).strip() for i, name in enumerate(first[5]) if i > 0 and name}
        if len(set(names.values())) != len(names):
            raise ValueError("Duplicate IRR anchor ISO codes")
        dates, records = [], []
        for row in rows:
            date = _period(row[0])
            if date is None:
                continue
            dates.append(date)
            records.append({name: (None if i >= len(row) or row[i] is None
                                   or str(row[i]).strip().lower() in ("n.a.", "n.a", "na", "", ".")
                                   else str(row[i]).strip()) for i, name in names.items()})
        data = pd.DataFrame(records, index=pd.PeriodIndex(dates, freq="M", name="period"))
        if not data.index.is_unique:
            raise ValueError("Duplicate IRR anchor months")
        return data
    finally:
        workbook.close()


def build_regime_history(raw_dir: Path, sample: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cover the 39 sample currencies plus the three explicitly excluded USD links."""
    raw_dir = Path(raw_dir)
    manifest = json.loads((raw_dir/"download_manifest.json").read_text())
    releases = {"2021_stable": "November 2021 stable", "2026_beta": "October 2026 beta"}
    dates = pd.period_range(**sample["monthly_window"], freq="M")
    entries = {c["currency"]: c for c in sample["currencies"]}
    entries.update({c["currency"]: {"currency": c["currency"], "area": c["area"],
                                    "first_eligible_month": str(dates.min())}
                    for c in sample["excluded_reference_areas"]})
    if set(entries) - set(COUNTRY_MAP):
        raise ValueError("Missing explicit currency-to-country mapping")
    tables, codebooks, sources = [], {}, {}
    for release, label in releases.items():
        regime_name, anchor_name = f"irr_regimes_{release}.xlsx", f"irr_anchors_{release}.xlsx"
        for name in (regime_name, anchor_name):
            digest = _hash(raw_dir/name)
            if digest != manifest["files"][name]["sha256"]:
                raise ValueError(f"IRR source hash mismatch: {name}")
            sources[name] = {**manifest["files"][name], "sha256": digest}
        regimes, codebooks[release] = read_irr_regimes(raw_dir/regime_name)
        anchors = read_irr_anchors(raw_dir/anchor_name)
        endpoint = pd.Period("2019-12" if release == "2021_stable" else "2025-12", "M")
        if regimes.index.max() > endpoint or anchors.index.max() > endpoint:
            raise ValueError("IRR observations exceed the pinned release endpoint")
        for currency, entry in sorted(entries.items()):
            country, iso = COUNTRY_MAP[currency]
            if country is not None and (country not in regimes or iso not in anchors):
                raise ValueError(f"Unmatched IRR source mapping: {currency}")
            code = regimes[country].reindex(dates) if country else pd.Series(np.nan, index=dates)
            anchor = anchors[iso].reindex(dates) if iso else pd.Series(None, index=dates, dtype="object")
            launched = dates >= pd.Period(entry["first_eligible_month"], "M")
            code, anchor = code.where(launched), anchor.where(launched)
            tables.append(pd.DataFrame({
                "period": dates, "currency": currency, "release": release,
                "irr_fine_code": code.to_numpy(), "irr_family": code.map(FAMILIES).to_numpy(),
                "irr_anchor_label": anchor.to_numpy(), "irr_country": country, "irr_iso3": iso,
                "mapping_status": "currency_union_reference_not_national_regime" if currency == "EUR"
                else "not_present_in_IRR_workbooks" if currency == "TWD" else "explicit_country_mapping",
                "in_forecasting_roster": currency in {c["currency"] for c in sample["currencies"]},
                "forecast_eligible": False, "source_release": label,
            }))
    history = pd.concat(tables, ignore_index=True)
    episodes = []
    for (currency, release), frame in history.groupby(["currency", "release"], sort=True):
        frame = frame.sort_values("period")
        keys = frame[["irr_fine_code", "irr_anchor_label"]].astype(object).fillna("__missing__")
        groups = keys.ne(keys.shift()).any(axis=1).cumsum()
        for _, block in frame.groupby(groups):
            if block.irr_fine_code.isna().all():
                continue
            first = block.iloc[0]
            episodes.append({"currency": currency, "release": release, "start": str(block.period.min()),
                             "end": str(block.period.max()), "months": len(block),
                             "irr_fine_code": int(first.irr_fine_code), "irr_family": first.irr_family,
                             "irr_anchor_label": first.irr_anchor_label, "forecast_eligible": False})
    metadata = {"source_sha256": {name: value["sha256"] for name, value in sources.items()},
                "sources": sources, "codebooks": codebooks, "currency_mapping": COUNTRY_MAP,
                "use": "Retrospective descriptive only; no historical as-of publication dates",
                "2026": "No extrapolation beyond the source's 2025-12 endpoint",
                "missing": "Taiwan is absent; euro area is not assigned another country's classification"}
    return history, pd.DataFrame(episodes), metadata


def build_policy_audit(*, observations: pd.DataFrame, sample: dict, forecast_fx: pd.DataFrame,
                       registry: dict, updates: dict, extra_features: tuple[str, ...],
                       original_registry: dict, original_updates: dict, raw_dir: Path,
                       delay_months: int = 0, recent_months: int = 3) -> tuple[dict, dict]:
    """Compare prior encoding, raw availability, historical regimes and new assertions."""
    from fx_forecasting.data.arrangements import build_arrangement_features
    from fx_forecasting.data.panel import _source

    history, episodes, metadata = build_regime_history(raw_dir, sample)
    dates = forecast_fx.index
    currencies = sorted(history.currency.unique())
    current = build_arrangement_features(dates, currencies, registry, updates,
                                         extra_state_features=extra_features,
                                         delay_months=delay_months, recent_months=recent_months)
    previous = build_arrangement_features(dates, currencies, original_registry, original_updates)
    entries = {c["currency"]: c for c in sample["currencies"]}
    entries.update({c["currency"]: {"currency": c["currency"], "area": c["area"],
                                    "first_eligible_month": str(dates.min()),
                                    "source_series": {"fx": f"M:{c['area']}:{c['currency']}:E"}}
                    for c in sample["excluded_reference_areas"]})
    source_fx = pd.DataFrame(index=dates)
    sample_mask = pd.DataFrame(False, index=dates, columns=currencies)
    for currency in currencies:
        entry = entries[currency]
        source_fx[currency] = _source(observations, "WS_XRU", entry["source_series"]["fx"], dates)
        source_fx[currency] = source_fx[currency].where(source_fx[currency].gt(0)
                                                       & (dates >= pd.Period(entry["first_eligible_month"], "M")))
        if currency not in forecast_fx:
            sample_mask[currency] = True
        for interval in sample["excluded_month_intervals"]:
            if interval["area"] == entry["area"]:
                sample_mask.loc[interval["start"]:interval["end"], currency] = True
    latest = history.loc[history.release.eq("2026_beta")].set_index(["period", "currency"]).sort_index()
    latest["raw_fx_lcu_per_usd"] = source_fx.rename_axis(index="period", columns="currency").stack().reindex(latest.index)
    latest["forecast_fx_observed"] = forecast_fx.reindex(columns=currencies).rename_axis(
        index="period", columns="currency").stack().reindex(latest.index).notna()
    latest["masked_by_forecasting_sample_rule"] = sample_mask.rename_axis(
        index="period", columns="currency").stack().reindex(latest.index)
    descriptive = latest.join(current.values)
    state_names = [name for name in current.values if name not in
                   ("months_since_recorded_announcement", "recorded_announcement_recent")]
    prior_state = [name for name in previous.values if name not in
                   ("months_since_recorded_announcement", "recorded_announcement_recent")]
    before_counts = pd.Series([e["currency"] for e in original_registry["events"]]).value_counts()
    after_counts = pd.Series([e["currency"] for e in registry["events"]]).value_counts()
    rows = []
    for currency in currencies:
        data = descriptive.xs(currency, level="currency")
        observed = data.loc[data.irr_fine_code.notna()]
        old = previous.values.xs(currency, level="currency")
        rows.append({
            "currency": currency, "in_forecasting_roster": currency in forecast_fx,
            "raw_fx_months": int(source_fx[currency].notna().sum()),
            "forecast_sample_masked_months": int(sample_mask[currency].sum()),
            "prior_registry_events": int(before_counts.get(currency, 0)),
            "new_registry_events": int(after_counts.get(currency, 0)),
            "prior_state_fields_observed": int(old[prior_state].notna().any().sum()),
            "new_state_fields_observed": int(data[state_names].notna().any().sum()),
            "irr_classified_months": len(observed),
            "irr_first_month": str(observed.index.min()) if len(observed) else None,
            "irr_last_month": str(observed.index.max()) if len(observed) else None,
            "irr_latest_family": observed.irr_family.iloc[-1] if len(observed) else None,
            "irr_latest_anchor_label": observed.irr_anchor_label.iloc[-1] if len(observed) else None,
            "irr_families_in_sample": " | ".join(sorted(observed.irr_family.unique())),
            "irr_mapping_status": data.mapping_status.iloc[0],
            "assessment": "existing_selected_assertions_expanded" if before_counts.get(currency, 0)
            else "new_dated_assertions_added" if after_counts.get(currency, 0)
            else "currency_union_reference_not_assigned_a_national_regime" if currency == "EUR"
            else "historical_IRR_data_added_no_verified_public_assertion_in_selected_ledger",
        })
    stable = history.loc[history.release.eq("2021_stable")].set_index(["period", "currency"])
    beta = history.loc[history.release.eq("2026_beta")].set_index(["period", "currency"])
    common = stable[["irr_fine_code", "irr_anchor_label"]].add_suffix("_stable").join(
        beta[["irr_fine_code", "irr_anchor_label"]].add_suffix("_beta"))
    common = common.loc[(common.index.get_level_values("period") <= pd.Period("2019-12", "M"))
                        & common.irr_fine_code_stable.notna() & common.irr_fine_code_beta.notna()].copy()
    common["fine_code_changed"] = common.irr_fine_code_stable.ne(common.irr_fine_code_beta)
    common["anchor_label_changed"] = common.irr_anchor_label_stable.fillna("__unknown__").ne(
        common.irr_anchor_label_beta.fillna("__unknown__"))
    metadata["comparison_limit"] = "Code definitions changed between releases; equal codes are not proof of equal semantics"
    metadata["source_months"] = len(dates)
    metadata["universe"] = currencies
    tables = {"descriptive_regime_history.parquet": history,
              "descriptive_policy_panel.parquet": descriptive,
              "descriptive_announcement_provenance.parquet": current.provenance,
              "historical_policy_episodes.csv": episodes,
              "currency_policy_audit.csv": pd.DataFrame(rows),
              "irr_release_comparison.parquet": common}
    return tables, metadata
