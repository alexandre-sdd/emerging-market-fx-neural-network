"""Country-level geopolitical risk inputs, one series per currency.

The index is the share of articles in ten US, UK and Canadian newspapers that
mention geopolitical tensions together with a country (GPRC columns of the
GPR workbook also used by the US politics study). For forecast month t, with
x = log(offset + share) and the index of month t - lag:

    cgpr_level      3-month mean of x, minus the mean of x over the 60 months
                    before those 3 months, divided by their standard deviation
    cgpr_rise       change of the 3-month mean over 3 months, same divisor
    cgpr_vs_world   cgpr_level minus the same measure for the world index

Currencies without a country series are missing. Shares are a revised
history, not the values known in real time.

References:
    Caldara, D. and Iacoviello, M. (2022). Measuring Geopolitical Risk.
    American Economic Review, 112(4), 1194-1225.
"""

from __future__ import annotations

# Standard library imports
import json
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd

# Local application imports
from fx_forecasting.config import PROJECT_ROOT, RAW_DIR

COUNTRY_RISK_CONFIG = PROJECT_ROOT / "config" / "country_risk.json"
COUNTRY_RISK_CSV = RAW_DIR / "gpr" / "gpr_country_monthly.csv"
COUNTRY_RISK_FEATURES = ("cgpr_level", "cgpr_rise", "cgpr_vs_world")
WORLD = "WORLD"


def load_country_risk_settings(path: Path = COUNTRY_RISK_CONFIG) -> dict:
    """
    Read the study settings.

    Parameters
    ----------
    path : Path
        config/country_risk.json.

    Returns
    -------
    dict
        Parsed settings.
    """
    return json.loads(Path(path).read_text())


def convert_country_risk(workbook: Path, settings: dict, output: Path = COUNTRY_RISK_CSV) -> Path:
    """
    Extract the country and world series of the GPR workbook to CSV.

    Parameters
    ----------
    workbook : Path
        data_gpr_export.xls, as downloaded by build_us_political_features.py.
    settings : dict
        config/country_risk.json.
    output : Path
        CSV to write.

    Returns
    -------
    Path
        The CSV: column ``month``, one column per ISO3 country (percent of
        articles) and ``WORLD``. Reading the .xls file needs ``xlrd``.
    """
    source = settings["source"]
    raw = pd.read_excel(workbook)
    months = pd.PeriodIndex(pd.to_datetime(raw["month"]), freq="M")
    needed = sorted({iso for members in settings["countries"].values() for iso in members})
    table = raw[[source["column_prefix"] + iso for iso in needed]].set_axis(needed, axis=1)
    table[WORLD] = raw[source["world_column"]]
    table.index = months.astype(str)
    table = table.dropna(how="all").rename_axis("month")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output)
    return Path(output)


def load_currency_risk(settings: dict, path: Path = COUNTRY_RISK_CSV) -> pd.DataFrame:
    """
    Monthly risk share per currency, plus the world index.

    Parameters
    ----------
    settings : dict
        config/country_risk.json (currency -> member countries).
    path : Path
        CSV written by `convert_country_risk`.

    Returns
    -------
    pd.DataFrame
        Monthly PeriodIndex; one column per covered currency (simple mean of
        its member countries) and ``WORLD``.

    Raises
    ------
    FileNotFoundError
        If the CSV has not been built.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/run_country_risk.py --convert first.")
    raw = pd.read_csv(path, index_col="month")
    raw.index = pd.PeriodIndex(raw.index, freq="M")
    out = pd.DataFrame({currency: raw[members].mean(axis=1) for currency, members in settings["countries"].items()})
    out[WORLD] = raw[WORLD]
    return out.asfreq("M")


def standardised_risk(risk: pd.DataFrame, options: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Level and 3-month rise of risk in units of each country's normal variation.

    Parameters
    ----------
    risk : pd.DataFrame
        Monthly shares (contiguous months), one column per series.
    options : dict
        ``features`` section: log_offset_percent, smoothing_months,
        normal_window_months.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (level, rise) on the same index. Only current and past months are used.
    """
    smooth, window = options["smoothing_months"], options["normal_window_months"]
    logs = np.log(options["log_offset_percent"] + risk)
    recent = logs.rolling(smooth, min_periods=smooth).mean()
    past = logs.shift(smooth).rolling(window, min_periods=window)
    spread = past.std()
    return (recent - past.mean()) / spread, (recent - recent.shift(smooth)) / spread


def build_country_risk_features(risk: pd.DataFrame, index: pd.MultiIndex, options: dict, *,
                                lagged: bool = True) -> pd.DataFrame:
    """
    Country-risk inputs on the feature panel's (period, currency) rows.

    Parameters
    ----------
    risk : pd.DataFrame
        Output of `load_currency_risk`.
    index : pd.MultiIndex
        ``FeaturePanel.local.index``.
    options : dict
        ``features`` section of the settings.
    lagged : bool
        False uses the index of month t itself (diagnostic only).

    Returns
    -------
    pd.DataFrame
        COUNTRY_RISK_FEATURES columns; missing for uncovered currencies.
    """
    level, rise = standardised_risk(risk, options)
    lag = options["publication_lag_months"] if lagged else 0
    wide = {"cgpr_level": level, "cgpr_rise": rise, "cgpr_vs_world": level.sub(level[WORLD], axis=0)}
    out = {}
    for name, frame in wide.items():
        long = frame.drop(columns=WORLD).shift(lag, freq="M").stack()
        out[name] = long.rename_axis(index.names).reindex(index)
    return pd.DataFrame(out, index=index)[list(COUNTRY_RISK_FEATURES)]
