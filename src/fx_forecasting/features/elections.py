"""National election inputs, one calendar per currency.

Known at the end of forecast month t:

    election_soon      an election is scheduled in months t+1 to t+3 and has
                       not been held yet (legal schedule, never the actual
                       date of a snap election)
    election_recent    an election was held in months t-2 to t
    *_x_emde           the same, for emerging-market currencies only

Sources: ETAD v1.0.0 up to 2023, completed by the sourced list of
config/elections.json. Choices (which elections count, EUR, CNY):
docs/elections/protocol.md.

References:
    Higashijima, M., Shimizu, N., Washida, H. and Yanai, Y. (2025). Election
    Timing across Autocracy and Democracy (ETAD). Electoral Studies, 96.
    Stein, E. and Streb, J. (2004). Elections and the timing of devaluations.
    Journal of International Economics, 63(1), 119-145.
"""

from __future__ import annotations

# Standard library imports
import json
from pathlib import Path

# Third-party library imports
import pandas as pd

# Local application imports
from fx_forecasting.config import PROJECT_ROOT, RAW_DIR

ELECTIONS_CONFIG = PROJECT_ROOT / "config" / "elections.json"
ETAD_DIR = RAW_DIR / "etad"
ELECTION_FEATURES = ("election_soon", "election_recent", "election_soon_x_emde", "election_recent_x_emde")


def load_election_settings(path: Path = ELECTIONS_CONFIG) -> dict:
    """
    Read the study settings.

    Parameters
    ----------
    path : Path
        config/elections.json.

    Returns
    -------
    dict
        Parsed settings, including the added elections.
    """
    return json.loads(Path(path).read_text())


def load_elections(settings: dict, *, executive_only: bool = False, directory: Path = ETAD_DIR) -> pd.DataFrame:
    """
    Elections counted by the protocol, one row per country and month.

    Parameters
    ----------
    settings : dict
        config/elections.json.
    executive_only : bool
        Keep only votes that choose the executive: presidential elections in
        presidential systems, lower-house elections elsewhere.
    directory : Path
        Folder of the ETAD CSV.

    Returns
    -------
    pd.DataFrame
        Columns iso3, held and scheduled (monthly periods; scheduled is
        missing when an early election has no earlier schedule on record).

    Raises
    ------
    FileNotFoundError
        If the ETAD CSV is missing (its URL is in config/elections.json).
    """
    path = Path(directory) / settings["source"]["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; download it from {settings['source']['url']}.")
    etad = pd.read_csv(path, parse_dates=["held_date", "sche_date"]).dropna(subset=["held_date"])
    unknown_schedule = etad.timing2.eq(-1) & etad.dif_days.eq(0)
    etad = pd.DataFrame({"iso3": etad.iso3.replace(settings["iso_aliases"]), "type": etad.etype2,
                         "held": etad.held_date, "scheduled": etad.sche_date.mask(unknown_schedule)})
    added = pd.DataFrame(settings["added_elections"])[["iso3", "type", "held", "scheduled"]]
    added[["held", "scheduled"]] = added[["held", "scheduled"]].apply(pd.to_datetime)
    table = pd.concat([etad, added], ignore_index=True)
    table["held"], table["scheduled"] = table.held.dt.to_period("M"), table.scheduled.dt.to_period("M")
    table = table.drop_duplicates(["iso3", "type", "held"])  # an added election may already be in ETAD
    presidential = table.type.eq("presidential")
    if executive_only:
        keep = presidential.eq(table.iso3.isin(settings["presidential_systems"]))
    else:
        keep = ~(presidential & table.iso3.isin(settings["ceremonial_presidents"]))
    return table[keep].sort_values(["iso3", "held"]).drop_duplicates(["iso3", "held", "scheduled"])[
        ["iso3", "held", "scheduled"]].reset_index(drop=True)


def country_windows(elections: pd.DataFrame, months: pd.PeriodIndex, options: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    "Soon" and "recent" indicators per country.

    Parameters
    ----------
    elections : pd.DataFrame
        Output of `load_elections`.
    months : pd.PeriodIndex
        Forecast months.
    options : dict
        ``features`` section: soon_months, recent_months.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        0/1 tables (months x ISO3). A vote held before month t ends no longer
        counts as coming, whatever its schedule.
    """
    countries = sorted(elections.iso3.unique())
    soon = pd.DataFrame(0.0, index=months, columns=countries)
    recent = soon.copy()
    for row in elections.itertuples():
        recent.loc[(months >= row.held) & (months < row.held + options["recent_months"]), row.iso3] = 1.0
        if not pd.isna(row.scheduled):
            coming = (months >= row.scheduled - options["soon_months"]) & (months < row.scheduled) & (months < row.held)
            soon.loc[coming, row.iso3] = 1.0
    return soon, recent


def build_election_features(elections: pd.DataFrame, index: pd.MultiIndex, settings: dict,
                            emerging: set[str]) -> pd.DataFrame:
    """
    Election inputs on the feature panel's (period, currency) rows.

    Parameters
    ----------
    elections : pd.DataFrame
        Output of `load_elections`.
    index : pd.MultiIndex
        ``FeaturePanel.local.index``.
    settings : dict
        config/elections.json; a currency with several countries gets their
        mean, one with none gets 0.
    emerging : set[str]
        Emerging-market currencies.

    Returns
    -------
    pd.DataFrame
        ELECTION_FEATURES columns, never missing.
    """
    months = index.get_level_values("period").unique().sort_values()
    out = pd.DataFrame(index=index)
    for name, table in zip(ELECTION_FEATURES[:2], country_windows(elections, months, settings["features"])):
        wide = pd.DataFrame({currency: table[members].mean(axis=1) if members else 0.0
                             for currency, members in settings["countries"].items()}, index=months)
        out[name] = wide.stack().rename_axis(index.names).reindex(index)
    flag = index.get_level_values("currency").isin(emerging).astype(float)
    for name in ELECTION_FEATURES[:2]:
        out[f"{name}_x_emde"] = out[name] * flag
    return out[list(ELECTION_FEATURES)]
