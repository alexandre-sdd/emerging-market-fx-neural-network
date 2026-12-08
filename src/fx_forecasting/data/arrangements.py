"""Origin-time encodings of a selected public-announcement registry.

Values describe the last documented assertion, not a complete current regime
classification. No unrecorded country/feature is inferred to be zero. A later
termination clears the level only once that termination becomes public.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


STATE_FEATURES = (
    "announced_basket_reference", "announced_usd_daily_band_pct",
    "announced_eur_band_pct", "announced_eur_floor_active", "announced_eur_floor_level",
)
ARRANGEMENT_FEATURES = (*STATE_FEATURES, "months_since_recorded_announcement",
                        "recorded_announcement_recent")


@dataclass
class ArrangementPanel:
    values: pd.DataFrame
    provenance: pd.DataFrame
    events: pd.DataFrame


def build_arrangement_features(dates: pd.PeriodIndex, currencies: list[str], registry: dict,
                               updates: dict, *, delay_months: int = 0,
                               recent_months: int = 3,
                               extra_state_features: tuple[str, ...] = ()) -> ArrangementPanel:
    """Apply public announcements and effective field updates independently.

    Recency is about the selected registry's announcements, not all events.
    Unknown history before the first recorded announcement remains missing.
    A state update enters at max(public month + delay, effective month).
    """
    if (not isinstance(dates, pd.PeriodIndex) or dates.freqstr != "M" or dates.empty
            or not dates.equals(pd.period_range(dates.min(), dates.max(), freq="M"))
            or len(currencies) != len(set(currencies))):
        raise ValueError("Need a complete monthly calendar and unique currencies")
    if (isinstance(delay_months, bool) or not isinstance(delay_months, int) or delay_months < 0
            or isinstance(recent_months, bool) or not isinstance(recent_months, int) or recent_months < 1):
        raise ValueError("Announcement delay/persistence must be nonnegative/positive integers")
    if (len(set(extra_state_features)) != len(extra_state_features)
            or set(extra_state_features) & set(ARRANGEMENT_FEATURES)):
        raise ValueError("Additional arrangement features must be unique and new")
    state_features = (*STATE_FEATURES, *extra_state_features)
    feature_names = (*state_features, *ARRANGEMENT_FEATURES[-2:])
    records = registry["events"]
    ids = [event["id"] for event in records]
    if len(ids) != len(set(ids)) or set(updates) != set(ids):
        raise ValueError("Feature updates must match unique registry event IDs exactly")
    index = pd.MultiIndex.from_product([dates, currencies], names=["period", "currency"])
    values = pd.DataFrame(np.nan, index=index, columns=feature_names)
    provenance = pd.DataFrame(index=index)
    for feature in feature_names:
        provenance[f"{feature}__event_id"] = pd.Series(index=index, dtype="object")
        provenance[f"{feature}__available_month"] = pd.Series(index=index, dtype="object")
    event_rows = []
    for event in records:
        if not event.get("source_urls") or not event.get("public_date") or not event.get("effective_date"):
            raise ValueError(f"Missing verified source/public/effective date: {event['id']}")
        public = pd.Timestamp(event["public_date"])
        effective = pd.Timestamp(event["effective_date"])
        available = public.to_period("M") + delay_months
        state_start = max(available, effective.to_period("M"))
        changes = updates[event["id"]]
        if set(changes) - set(state_features):
            raise ValueError(f"Unknown arrangement features in {event['id']}")
        for feature, value in changes.items():
            if value is not None and (isinstance(value, bool) or not np.isfinite(value)):
                raise ValueError(f"Nonfinite/non-numeric update: {feature}")
        event_rows.append({"event_id": event["id"], "currency": event["currency"],
                           "public_date": str(public.date()), "effective_date": str(effective.date()),
                           "announcement_available_month": str(available),
                           "state_available_month": str(state_start),
                           "evidence_type": event.get("evidence_type", "unspecified"),
                           "source_urls": " | ".join(event["source_urls"]),
                           "feature_updates": changes})
    # For each field, latest effective/public information wins. Stable public-day
    # ordering resolves two releases within the same monthly origin.
    ordered = sorted(event_rows, key=lambda r: (r["state_available_month"], r["effective_date"],
                                               r["public_date"], r["event_id"]))
    for event in ordered:
        currency = event["currency"]
        if currency not in currencies:
            continue
        mask = ((index.get_level_values("currency") == currency)
                & (index.get_level_values("period") >= pd.Period(event["state_available_month"], "M")))
        for feature, value in event["feature_updates"].items():
            values.loc[mask, feature] = np.nan if value is None else float(value)
            provenance.loc[mask, f"{feature}__event_id"] = event["event_id"]
            provenance.loc[mask, f"{feature}__available_month"] = event["state_available_month"]
    for event in sorted(event_rows, key=lambda r: (r["announcement_available_month"], r["public_date"], r["event_id"])):
        if event["currency"] not in currencies:
            continue
        available = pd.Period(event["announcement_available_month"], "M")
        mask = ((index.get_level_values("currency") == event["currency"])
                & (index.get_level_values("period") >= available))
        ages = index.get_level_values("period")[mask].asi8 - available.ordinal
        values.loc[mask, "months_since_recorded_announcement"] = ages.astype(float)
        values.loc[mask, "recorded_announcement_recent"] = (ages < recent_months).astype(float)
        for feature in ARRANGEMENT_FEATURES[-2:]:
            provenance.loc[mask, f"{feature}__event_id"] = event["event_id"]
            provenance.loc[mask, f"{feature}__available_month"] = str(available)
    events = pd.DataFrame(event_rows)
    return ArrangementPanel(values, provenance, events)
