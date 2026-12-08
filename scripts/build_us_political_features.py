#!/usr/bin/env python3
"""Build the US political / Fed input tables used by scripts/run_us_politics.py.

Needs the ingested BIS data (scripts/download_data.py, scripts/process_data.py)
and the EPU and GPR indices (downloaded here with --download). Writes, under
data/external/:

    us_political_features.csv         monthly inputs common to all currencies
    fed_following_features.csv        per-currency follow-the-Fed inputs
    *_nolag.csv                       the same without publication lags
                                      (diagnostic upper bound only)

Usage:
    python scripts/build_us_political_features.py [--download]
"""

from __future__ import annotations

# Standard library imports
import argparse

# Local application imports
from fx_forecasting.data.external_indices import download_external_indices
from fx_forecasting.data.panel import build_feature_panel
from fx_forecasting.features.us_politics import load_observations, write_feature_files


def main() -> None:
    """Parse arguments, optionally download the indices, and write both versions of the inputs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="download EPU and GPR first (needs internet)")
    args = parser.parse_args()
    if args.download:
        for name, entry in download_external_indices().items():
            print(f"{name}: {entry['first']} to {entry['last']}")
    observations = load_observations()
    months = build_feature_panel(observations=observations).global_features.index
    for lagged in (True, False):
        for path in write_feature_files(observations, months, lagged=lagged).values():
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
