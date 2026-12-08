#!/usr/bin/env python3
"""Run the US political / Fed context experiments.

Each experiment writes CSV/JSON tables to reports/us_politics/<name>/:

    frozen_screen         first screen (one fit, test 2023-2026)            < 1 min
    robustness            yearly refits 2010-2026, placebo, noise, years    ~8 min
    fed_confirmation      Fed stance on 2004-2009 + placebo                 ~2 min
    fed_following         follows the Fed vs independent + placebo          ~1 min
    null_diagnostics      positive control and penalty grid                 ~1 min
    interactions_timing   interactions and no-lag upper bound               ~1 min

Times are for 10 worker processes on an 11-core laptop (about 15 min in all). Settings (horizons,
samples, grids, number of draws, seeds) are in config/us_politics.json.
Build the inputs first with scripts/build_us_political_features.py.

Usage:
    python scripts/run_us_politics.py                      # all experiments
    python scripts/run_us_politics.py fed_confirmation     # one experiment
    python scripts/run_us_politics.py --quick              # smoke test, 2 draws
"""

from __future__ import annotations

# Standard library imports
import argparse
import dataclasses
from pathlib import Path

# Third-party library imports
import pandas as pd

# Local application imports
from fx_forecasting.evaluation.us_politics_experiments import (
    DEFAULT_OUTPUT_DIR, EXPERIMENTS, StudySettings, run_experiments)

QUICK_DRAWS = 2


def main() -> None:
    """Parse arguments, run the requested experiments and print their main tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", metavar="EXPERIMENT",
                        help=f"any of {', '.join(EXPERIMENTS)} (default: all)")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: all cores but one)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--quick", action="store_true",
                        help=f"{QUICK_DRAWS} placebo/noise draws and seeds only, to check the pipeline runs")
    args = parser.parse_args()
    unknown = set(args.experiments) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiment(s): {', '.join(sorted(unknown))}")
    settings = StudySettings.from_json()
    if args.quick:
        settings = dataclasses.replace(settings, placebo_draws=QUICK_DRAWS, noise_draws=QUICK_DRAWS,
                                       control_seeds=QUICK_DRAWS)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    for name, tables in run_experiments(args.experiments or list(EXPERIMENTS), output_dir=args.output_dir,
                                        workers=args.workers, settings=settings).items():
        print(f"\n=== {name} -> {args.output_dir / name}")
        for table_name, table in tables.items():
            if isinstance(table, dict):
                print(table)
            elif table_name in ("summary", "interactions", "penalty_grid"):
                print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
