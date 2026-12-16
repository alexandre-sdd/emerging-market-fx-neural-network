#!/usr/bin/env python3
"""Run the country geopolitical risk study (docs/country_risk/).

Needs the ingested BIS data and data/raw/gpr/data_gpr_export.xls
(scripts/build_us_political_features.py --download). Writes
reports/country_risk/.

Usage:
    python scripts/run_country_risk.py --convert     # first run: workbook to CSV, then the study
    python scripts/run_country_risk.py               # study only
    python scripts/run_country_risk.py --draws 2     # quick pipeline check
"""

from __future__ import annotations

# Standard library imports
import argparse
import json
from pathlib import Path

# Local application imports
from fx_forecasting.config import RAW_DIR
from fx_forecasting.evaluation.country_risk_study import DEFAULT_OUTPUT_DIR, run_country_risk
from fx_forecasting.features.country_risk import convert_country_risk, load_country_risk_settings


def main() -> None:
    """Parse arguments, convert the workbook if asked, run the study and print the verdict."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--convert", action="store_true", help="extract the country series from the workbook first")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores but one)")
    parser.add_argument("--draws", type=int, default=None, help="placebo draws (default: config)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.convert:
        settings = load_country_risk_settings()
        print("wrote", convert_country_risk(RAW_DIR / "gpr" / settings["source"]["file"], settings))
    result = run_country_risk(args.output_dir, workers=args.workers, draws=args.draws)
    print(json.dumps(result["verdict"], indent=2, default=bool))


if __name__ == "__main__":
    main()
