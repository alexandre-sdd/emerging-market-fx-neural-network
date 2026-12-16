#!/usr/bin/env python3
"""Run the national elections study (docs/elections/).

Needs the ingested BIS data and data/raw/etad/ETAD_v_1_0_0.csv (URL in
config/elections.json). Writes reports/elections/.

Usage:
    python scripts/run_elections.py               # full study
    python scripts/run_elections.py --draws 2     # fewer placebo draws, pipeline check
"""

from __future__ import annotations

# Standard library imports
import argparse
import json
from pathlib import Path

# Local application imports
from fx_forecasting.evaluation.election_study import DEFAULT_OUTPUT_DIR, run_elections


def main() -> None:
    """Parse arguments, run the study and print the verdict."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores but one)")
    parser.add_argument("--draws", type=int, default=None, help="placebo draws (default: config)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(run_elections(args.output_dir, workers=args.workers, draws=args.draws)["verdict"], indent=2,
                     default=bool))


if __name__ == "__main__":
    main()
