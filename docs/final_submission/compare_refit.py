"""Check a freshly rescored core refit against the pinned December forecast archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    """Require exact forecast keys and targets, then check all 48 excess RMSE scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Read-only December 1 core bundle")
    parser.add_argument("refit", type=Path, help="Fresh six-case runner output")
    parser.add_argument("audit", type=Path, help="Output of rescore.py on this refit")
    args = parser.parse_args()
    hashes = Path(__file__).parent / "prompt2/core/verified_hashes.json"
    expected = json.loads(hashes.read_text())
    audited = json.loads((args.audit / "verified_hashes.json").read_text())
    for directory, checks in [(args.cache, expected), (args.refit, audited)]:
        for name in ("predictions.parquet", "summary.csv", "manifest.json"):
            with (directory / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checks[name]:
                    raise ValueError(f"Hash mismatch for {directory / name}")
    # Re-summarizing archived cases creates a new top-level manifest without fitting.
    for name, digest in expected.items():
        if name.endswith("/complete.json") and audited[name] == digest:
            raise ValueError(f"Archived case reused: {name}. Check the refit path.")

    keys = ["origin", "currency", "horizon", "credit", "model", "seed"]
    old, new = [
        pd.read_parquet(folder / "predictions.parquet").set_index(keys).sort_index()
        for folder in (args.cache, args.refit)
    ]
    if not old.index.is_unique or not new.index.is_unique:
        raise ValueError("Duplicate forecast key")
    pd.testing.assert_series_equal(old.actual, new.actual, check_exact=True)
    print(f"{len(new):,} matching keys and actuals. Max forecast change "
          f"{(new.prediction - old.prediction).abs().max():.6g} log percentage points.")

    def scores(folder):
        summary = pd.read_csv(folder / "summary.csv")
        primary = summary.loc[summary.seed.eq(-1) & summary.group.eq("all")]
        ratios = primary.pivot(index=["horizon", "credit"], columns="model",
                               values="mean_currency_rmse_ratio_vs_rw")
        return 100 * (ratios - 1)

    saved, fitted = scores(args.cache), scores(args.refit)
    table = pd.read_csv(args.audit / "headline_six_cases.csv", index_col=["horizon", "credit"])
    table.columns.name = "model"
    pd.testing.assert_frame_equal(table, fitted, check_exact=True)
    deltas = table - saved
    deltas.to_csv(args.audit / "refit_deltas.csv")
    print(f"Max absolute score change {deltas.abs().to_numpy().max():.6g} percentage points.")
    pd.testing.assert_frame_equal(table, saved, check_exact=False, rtol=0, atol=1e-10)
    if table.shape != (6, 8) or not np.isfinite(table).all().all():
        raise ValueError("Expected six cases and eight finite model scores per case.")
    if not table.random_walk.eq(0).all() or not table.drop(columns="random_walk").gt(0).all().all():
        raise ValueError("Review C1. No change did not lead every case outright.")
    print("All 48 scores agree within 1e-10 percentage points. No change led all six cases.")


if __name__ == "__main__":
    main()
