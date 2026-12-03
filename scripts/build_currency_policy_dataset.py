"""Build policy-enriched context-v2 while preserving the original v1 bundle."""

import argparse
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from fx_forecasting.data.forecast_dataset import build_forecast_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/processed/forecast_dataset_v2")
    parser.add_argument("--regime-dir", type=Path, default=ROOT/"data/raw/regimes")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    manifest = build_forecast_dataset(
        output_dir=args.output_dir, regime_dir=args.regime_dir,
        settings_path=ROOT/"config/forecast_dataset_v2.json",
        registry_path=ROOT/"config/currency_policy_events.json")
    print(f"Saved {len(manifest['outputs'])} hashed outputs; {len(manifest['local_features'])} local + "
          f"{len(manifest['global_features'])} shared predictor types")
    if args.archive:
        target = args.output_dir.with_suffix(".zip")
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in sorted([*manifest["outputs"], "manifest.json"]):
                archive.write(args.output_dir/name, arcname=f"{args.output_dir.name}/{name}")
        print("Shareable archive:", target)


if __name__ == "__main__":
    main()
