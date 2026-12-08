"""US political and Fed context inputs for the pooled forecast screen.

Two tables are built, both known at the end of forecast month t:

Monthly inputs common to every currency (`build_us_political_features`):

    us_pres_dem, us_house_dem, us_senate_dem   1 = Democratic control
    us_divided                                  1 = the president's party does not
                                                hold both chambers
    us_new_president                            1 in the first 12 months of a new
                                                president (not after a re-election)
    us_months_to_election                       months to the next November federal
                                                election (even years), 0 in that month
    log_epu, epu_chg_12m                        US Economic Policy Uncertainty (log
                                                level, 12-month log change x 100)
    log_gpr                                     Geopolitical Risk (log level)
    fed_taylor_gap                              US policy rate minus an inflation-only
                                                Taylor rule r* + pi + w (pi - pi*)

Per-currency inputs (`build_fed_following_features`), with D = 3-month
change of a policy rate in percentage points:

    follow_beta        slope of the domestic D on the US D over a trailing
                       60-month window (at least 36 observations); carried
                       forward while the Fed barely moves (s.d. of the US D
                       below 0.05 pp, e.g. at the zero lower bound)
    followed_move      follow_beta x US D, the part that tracks the Fed
    independent_move   domestic D - followed_move

Timing. Party control is known without delay. EPU and GPR are published
early the following month (lag 1). Policy rates and CPI inflation use the
reference lags of config/research_sample.json and the panel's one-month
causal carry. `lagged=False` removes every lag: diagnostic upper bound only,
never a usable forecast.

Party-control sources: inauguration dates (20 January) and the majority of
each Congress (3 January). The Senate was split 50-50 in 2001 and
2021-2023: control follows the vice president's party and the June 2001
Jeffords switch.

References:
    Taylor, J. (1993). Discretion versus policy rules in practice.
    Carnegie-Rochester Conference Series on Public Policy, 39, 195-214.
"""

from __future__ import annotations

# Standard library imports
import json
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd

# Local application imports
from fx_forecasting.config import INGESTED_DIR, PROJECT_ROOT
from fx_forecasting.data.external_indices import load_index
from fx_forecasting.data.panel import _carry_one, _source
from fx_forecasting.data.rolling_features import load_selected_fx

US_POLITICS_CONFIG = PROJECT_ROOT / "config" / "us_politics.json"
SAMPLE_CONFIG = PROJECT_ROOT / "config" / "research_sample.json"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"

# Control periods: (first month, party[, president]); each lasts until the next entry.
PRESIDENT_TERMS = [("1993-01", "D", "Clinton"), ("2001-01", "R", "Bush"), ("2009-01", "D", "Obama"),
                   ("2017-01", "R", "Trump"), ("2021-01", "D", "Biden"), ("2025-01", "R", "Trump")]
HOUSE_MAJORITY = [("1993-01", "D"), ("1995-01", "R"), ("2007-01", "D"), ("2011-01", "R"),
                  ("2019-01", "D"), ("2023-01", "R")]
SENATE_MAJORITY = [("1993-01", "D"), ("1995-01", "R"), ("2001-06", "D"), ("2003-01", "R"),
                   ("2007-01", "D"), ("2015-01", "R"), ("2021-01", "D"), ("2025-01", "R")]
NEW_PRESIDENT_MONTHS = 12

PARTY_CONTROL = ("us_pres_dem", "us_house_dem", "us_senate_dem", "us_divided", "us_new_president",
                 "us_months_to_election")
UNCERTAINTY = ("log_epu", "epu_chg_12m", "log_gpr")
FED_STANCE = ("fed_taylor_gap",)
FOLLOW_THE_FED = ("follow_beta", "followed_move", "independent_move")
POLITICAL_FEATURES = (*PARTY_CONTROL, *UNCERTAINTY, *FED_STANCE)

US_POLICY_SERIES = "M:US"
US_CPI_SERIES = "M:US:628"


OBSERVATION_COLUMNS = ["dataset", "frequency", "series_id", "period", "value"]


def load_observations(ingested_dir: Path = INGESTED_DIR) -> pd.DataFrame:
    """
    Read the ingested BIS observations.

    Parameters
    ----------
    ingested_dir : Path
        Folder written by scripts/process_data.py.

    Returns
    -------
    pd.DataFrame
        Columns dataset, frequency, series_id, period, value.

    Raises
    ------
    FileNotFoundError
        If scripts/process_data.py has not been run.
    """
    path = Path(ingested_dir) / "observations.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/process_data.py first.")
    return pd.read_parquet(path, columns=OBSERVATION_COLUMNS)


def load_settings(path: Path = US_POLITICS_CONFIG) -> dict:
    """
    Read the US politics settings file.

    Parameters
    ----------
    path : Path
        JSON settings file (config/us_politics.json).

    Returns
    -------
    dict
        Parsed settings.
    """
    return json.loads(Path(path).read_text())


def _step_series(table: list[tuple], months: pd.PeriodIndex, column: int = 1) -> pd.Series:
    """Value of `table` (rows starting with a first month) in force in each month."""
    starts = pd.PeriodIndex([row[0] for row in table], freq="M")
    values = pd.Series([row[column] for row in table], index=starts)
    return values.reindex(values.index.union(months)).ffill().reindex(months)


def party_control(months: pd.PeriodIndex) -> pd.DataFrame:
    """
    Party-control inputs at the end of each month.

    Parameters
    ----------
    months : pd.PeriodIndex
        Monthly calendar (from January 1993 onward).

    Returns
    -------
    pd.DataFrame
        The six PARTY_CONTROL columns indexed by ``months``; 0/1 indicators
        as floats and ``us_months_to_election`` as an integer count.
    """
    president = _step_series(PRESIDENT_TERMS, months)
    house = _step_series(HOUSE_MAJORITY, months)
    senate = _step_series(SENATE_MAJORITY, months)
    person = _step_series(PRESIDENT_TERMS, months, column=2)
    new_term = person.ne(person.shift()) & person.shift().notna()
    term_number = new_term.cumsum()
    months_since_change = term_number.groupby(term_number).cumcount()
    year, month = months.year, months.month
    next_election_year = np.where(year % 2 == 0, np.where(month <= 11, year, year + 2), year + 1)
    return pd.DataFrame({
        "us_pres_dem": president.eq("D").astype(float),
        "us_house_dem": house.eq("D").astype(float),
        "us_senate_dem": senate.eq("D").astype(float),
        "us_divided": (~(house.eq(president) & senate.eq(president))).astype(float),
        "us_new_president": (term_number.gt(0) & months_since_change.lt(NEW_PRESIDENT_MONTHS)).astype(float),
        "us_months_to_election": (next_election_year - year) * 12 + 11 - month,
    }, index=months)


def taylor_rule_rate(inflation: pd.Series, settings: dict) -> pd.Series:
    """
    Inflation-only Taylor rule rate, r* + pi + w (pi - pi*).

    Parameters
    ----------
    inflation : pd.Series
        12-month CPI inflation in percent.
    settings : dict
        ``taylor_rule`` section: neutral_real_rate (r*), inflation_target
        (pi*), inflation_gap_weight (w).

    Returns
    -------
    pd.Series
        Rule rate in percent. BIS data has no output gap, so that term is
        omitted.
    """
    return (settings["neutral_real_rate"] + inflation
            + settings["inflation_gap_weight"] * (inflation - settings["inflation_target"]))


def build_us_political_features(observations: pd.DataFrame, months: pd.PeriodIndex, sample_config: dict,
                                settings: dict, *, lagged: bool = True) -> pd.DataFrame:
    """
    Monthly US political-context inputs, common to every currency.

    Parameters
    ----------
    observations : pd.DataFrame
        Ingested BIS observations (dataset, frequency, series_id, period, value).
    months : pd.PeriodIndex
        Monthly calendar of the feature panel.
    sample_config : dict
        config/research_sample.json (reference lags of policy and inflation).
    settings : dict
        config/us_politics.json.
    lagged : bool
        False removes all publication lags (diagnostic upper bound only).

    Returns
    -------
    pd.DataFrame
        POLITICAL_FEATURES columns indexed by ``months`` (name "period").
    """
    lags = sample_config["macro_availability"]["reference_lags_months"]
    index_lag = settings["feature_timing"]["uncertainty_index_lag_months"] if lagged else 0
    policy_lag = lags["policy"] if lagged else 0
    inflation_lag = lags["cpi_inflation"] if lagged else 0

    out = party_control(months)
    epu, gpr = np.log(load_index("epu")), np.log(load_index("gpr"))  # contiguous monthly series
    out["log_epu"] = epu.shift(index_lag).reindex(months)
    out["epu_chg_12m"] = (100 * epu.diff(12)).shift(index_lag).reindex(months)
    out["log_gpr"] = gpr.shift(index_lag).reindex(months)

    us_policy, _ = _carry_one(_source(observations, "WS_CBPOL", US_POLICY_SERIES, months))
    us_cpi = _source(observations, "WS_LONG_CPI", US_CPI_SERIES, months)
    us_inflation, _ = _carry_one(100 * np.log(us_cpi.where(us_cpi.gt(0))).diff(12))
    inflation = us_inflation.shift(inflation_lag)
    out["fed_taylor_gap"] = us_policy.shift(policy_lag) - taylor_rule_rate(inflation, settings["taylor_rule"])
    out.index.name = "period"
    return out[list(POLITICAL_FEATURES)]


def rolling_follow_beta(domestic_change: pd.Series, us_change: pd.Series, settings: dict) -> pd.Series:
    """
    Trailing OLS slope of domestic policy changes on US policy changes.

    Parameters
    ----------
    domestic_change, us_change : pd.Series
        Policy-rate changes on the same monthly index, percentage points.
    settings : dict
        ``follow_the_fed`` section: window_months, minimum_observations,
        minimum_us_change_sd.

    Returns
    -------
    pd.Series
        Slope estimated on months where both changes exist; windows where
        the US change barely varies give no estimate and the last valid
        slope is carried forward.
    """
    window, minimum = settings["window_months"], settings["minimum_observations"]
    x = us_change.where(domestic_change.notna())
    y = domestic_change.where(us_change.notna())
    mean_x = x.rolling(window, min_periods=minimum).mean()
    mean_y = y.rolling(window, min_periods=minimum).mean()
    covariance = (x * y).rolling(window, min_periods=minimum).mean() - mean_x * mean_y
    variance = x.rolling(window, min_periods=minimum).var(ddof=0)
    us_moves = us_change.rolling(window, min_periods=minimum).std() >= settings["minimum_us_change_sd"]
    return (covariance / variance).where(us_moves).ffill()


def build_fed_following_features(observations: pd.DataFrame, sample_config: dict, settings: dict, *,
                                 lagged: bool = True, ingested_dir: Path = INGESTED_DIR) -> pd.DataFrame:
    """
    Per-currency split of policy moves into Fed-following and independent parts.

    Parameters
    ----------
    observations : pd.DataFrame
        Ingested BIS observations.
    sample_config : dict
        config/research_sample.json (roster, policy series, eligibility, lags).
    settings : dict
        config/us_politics.json.
    lagged : bool
        False removes the policy publication lag (diagnostic only).
    ingested_dir : Path
        Folder of the ingested BIS data (used for the FX calendar).

    Returns
    -------
    pd.DataFrame
        FOLLOW_THE_FED columns on a (period, currency) MultiIndex. Currencies
        without a BIS policy rate are missing (the screen then uses the
        training median and a missing indicator).
    """
    fx, _, _ = load_selected_fx(ingested_dir, SAMPLE_CONFIG, observations=observations)
    months, currencies = fx.index, fx.columns
    entries = {entry["currency"]: entry for entry in sample_config["currencies"]}
    domestic = pd.DataFrame(np.nan, index=months, columns=currencies)
    for currency in currencies:
        source = entries[currency]["source_series"]["policy"]
        if source is not None:
            values = _source(observations, "WS_CBPOL", source, months)
            domestic[currency] = values.where(months >= pd.Period(entries[currency]["first_eligible_month"], "M"))
    domestic, _ = _carry_one(domestic)
    us_policy, _ = _carry_one(_source(observations, "WS_CBPOL", US_POLICY_SERIES, months))

    step = settings["follow_the_fed"]["change_months"]
    domestic_change, us_change = domestic.diff(step), us_policy.diff(step)
    beta = pd.DataFrame({c: rolling_follow_beta(domestic_change[c], us_change, settings["follow_the_fed"])
                         for c in currencies}).where(domestic_change.notna())
    followed = beta.mul(us_change, axis=0)
    lag = sample_config["macro_availability"]["reference_lags_months"]["policy"] if lagged else 0
    wide = {"follow_beta": beta, "followed_move": followed, "independent_move": domestic_change - followed}
    long = pd.DataFrame({name: frame.shift(lag).stack(future_stack=True) for name, frame in wide.items()})
    long.index.names = ["period", "currency"]
    return long


def feature_paths(lagged: bool = True, directory: Path = EXTERNAL_DIR) -> dict[str, Path]:
    """
    CSV paths of the two feature tables.

    Parameters
    ----------
    lagged : bool
        False gives the no-lag diagnostic files (suffix ``_nolag``).
    directory : Path
        Output folder.

    Returns
    -------
    dict[str, Path]
        Keys "political" and "follow".
    """
    suffix = "" if lagged else "_nolag"
    return {"political": Path(directory) / f"us_political_features{suffix}.csv",
            "follow": Path(directory) / f"fed_following_features{suffix}.csv"}


def write_feature_files(observations: pd.DataFrame, months: pd.PeriodIndex, *, lagged: bool = True,
                        directory: Path = EXTERNAL_DIR) -> dict[str, Path]:
    """
    Build both feature tables and save them as CSV.

    Parameters
    ----------
    observations : pd.DataFrame
        Ingested BIS observations.
    months : pd.PeriodIndex
        Monthly calendar of the feature panel.
    lagged : bool
        False writes the no-lag diagnostic version.
    directory : Path
        Output folder.

    Returns
    -------
    dict[str, Path]
        Paths written.
    """
    settings, sample = load_settings(), json.loads(SAMPLE_CONFIG.read_text())
    paths = feature_paths(lagged, directory)
    Path(directory).mkdir(parents=True, exist_ok=True)
    political = build_us_political_features(observations, months, sample, settings, lagged=lagged)
    political.set_axis(political.index.astype(str), axis=0).to_csv(paths["political"])
    follow = build_fed_following_features(observations, sample, settings, lagged=lagged).reset_index()
    follow.assign(period=follow["period"].astype(str)).to_csv(paths["follow"], index=False)
    return paths


def load_feature_files(global_index: pd.PeriodIndex, local_index: pd.MultiIndex, *, lagged: bool = True,
                       directory: Path = EXTERNAL_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read both feature tables aligned on the feature panel's axes.

    Parameters
    ----------
    global_index : pd.PeriodIndex
        ``FeaturePanel.global_features.index``.
    local_index : pd.MultiIndex
        ``FeaturePanel.local.index`` (period, currency).
    lagged : bool
        False reads the no-lag diagnostic files.
    directory : Path
        Folder of the CSV files.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Monthly political inputs and per-currency Fed-following inputs.

    Raises
    ------
    FileNotFoundError
        If the files were not built (scripts/build_us_political_features.py).
    """
    paths = feature_paths(lagged, directory)
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run scripts/build_us_political_features.py first.")
    political = pd.read_csv(paths["political"], index_col="period")
    political.index = pd.PeriodIndex(political.index, freq="M")
    follow = pd.read_csv(paths["follow"])
    follow["period"] = pd.PeriodIndex(follow["period"], freq="M")
    follow = follow.set_index(["period", "currency"]).reindex(local_index)
    return political.reindex(global_index), follow
