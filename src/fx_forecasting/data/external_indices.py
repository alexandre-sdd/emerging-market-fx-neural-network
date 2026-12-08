"""Download and load the two non-BIS monthly indices of the US politics study.

- EPU: US news-based Economic Policy Uncertainty index, sheet
  "Main News Index" of the authors' Excel file.
- GPR: Geopolitical Risk index, column GPR of the authors' Excel file.

`download_external_indices` saves each original file under data/raw/<name>/,
converts it to a two-column CSV (month, value) and records URL, download
time and SHA-256 in data/raw/external_manifest.json. `load_index` reads the
CSV only, so the rest of the project never parses Excel files.

Both indices are recomputed by their authors when newspaper archives change:
values are the download vintage, not the values known in real time.

References:
    Baker, S., Bloom, N. and Davis, S. (2016). Measuring Economic Policy
    Uncertainty. Quarterly Journal of Economics, 131(4), 1593-1636.
    Caldara, D. and Iacoviello, M. (2022). Measuring Geopolitical Risk.
    American Economic Review, 112(4), 1194-1225.
"""

from __future__ import annotations

# Standard library imports
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Third-party library imports
import pandas as pd

# Local application imports
from fx_forecasting.config import PROJECT_ROOT, RAW_DIR

US_POLITICS_CONFIG = PROJECT_ROOT / "config" / "us_politics.json"
EXTERNAL_MANIFEST = RAW_DIR / "external_manifest.json"


def index_sources(config_path: Path = US_POLITICS_CONFIG) -> dict[str, dict]:
    """
    Return the download settings of each external index.

    Parameters
    ----------
    config_path : Path
        JSON settings file with an ``external_indices`` section.

    Returns
    -------
    dict[str, dict]
        Index name ("epu", "gpr") -> url, file, sheet, month/value columns.
    """
    return json.loads(Path(config_path).read_text())["external_indices"]


def index_csv_path(name: str, raw_dir: Path = RAW_DIR) -> Path:
    """
    Path of the converted monthly CSV of one index.

    Parameters
    ----------
    name : str
        Index name, "epu" or "gpr".
    raw_dir : Path
        Raw-data folder.

    Returns
    -------
    Path
        ``raw_dir/<name>/<name>_monthly.csv``.
    """
    return Path(raw_dir) / name / f"{name}_monthly.csv"


def convert_index_file(name: str, path: Path, source: dict) -> pd.Series:
    """
    Read an index's original Excel file into a monthly series.

    Parameters
    ----------
    name : str
        Index name; "epu" files have separate Year and Month columns,
        other files a single date column (``source["month_column"]``).
    path : Path
        Downloaded Excel file.
    source : dict
        Entry of ``index_sources()`` for this index.

    Returns
    -------
    pd.Series
        Index values on a monthly PeriodIndex, sorted, without missing values.
    """
    if name == "epu":
        frame = pd.read_excel(path, sheet_name=source["sheet"])
        frame = frame[pd.to_numeric(frame["Year"], errors="coerce").notna()]
        months = pd.PeriodIndex.from_fields(year=frame["Year"].astype(int), month=frame["Month"].astype(int),
                                            freq="M")
    else:
        frame = pd.read_excel(path) if source["sheet"] is None else pd.read_excel(path, sheet_name=source["sheet"])
        months = pd.PeriodIndex(pd.to_datetime(frame[source["month_column"]]), freq="M")
    values = frame[source["value_column"]].astype(float).to_numpy()
    return pd.Series(values, index=months, name=name).dropna().sort_index()


def download_external_indices(raw_dir: Path = RAW_DIR, config_path: Path = US_POLITICS_CONFIG) -> dict[str, dict]:
    """
    Download both indices, convert them to CSV and update the manifest.

    Parameters
    ----------
    raw_dir : Path
        Raw-data folder; one subfolder per index is created.
    config_path : Path
        Settings file with the download URLs.

    Returns
    -------
    dict[str, dict]
        Manifest entries written (url, file, download time, SHA-256, first
        and last month).

    Notes
    -----
    Reading the GPR .xls file needs the ``xlrd`` package and the EPU .xlsx
    file ``openpyxl``. Needs internet access.
    """
    manifest_path = Path(raw_dir) / EXTERNAL_MANIFEST.name
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name, source in index_sources(config_path).items():
        folder = Path(raw_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / source["file"]
        urllib.request.urlretrieve(source["url"], path)
        series = convert_index_file(name, path, source)
        series.rename_axis("month").to_csv(index_csv_path(name, raw_dir))
        manifest[name] = {"url": source["url"], "file": source["file"],
                          "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "first": str(series.index.min()), "last": str(series.index.max())}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_index(name: str, raw_dir: Path = RAW_DIR) -> pd.Series:
    """
    Load one converted monthly index.

    Parameters
    ----------
    name : str
        Index name, "epu" or "gpr".
    raw_dir : Path
        Raw-data folder.

    Returns
    -------
    pd.Series
        Index level on a monthly PeriodIndex.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist (run scripts/build_us_political_features.py
        with ``--download`` first).
    """
    path = index_csv_path(name, raw_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/build_us_political_features.py --download first.")
    frame = pd.read_csv(path)
    return pd.Series(frame[name].to_numpy(float), index=pd.PeriodIndex(frame["month"], freq="M"), name=name)
