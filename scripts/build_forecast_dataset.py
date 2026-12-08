"""Build the expanded, versioned monthly FX forecasting dataset from local sources."""

import argparse
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from fx_forecasting.config import INGESTED_DIR, PROJECT_ROOT
from fx_forecasting.data.forecast_dataset import (
    DEFAULT_OUTPUT, DEFAULT_REGISTRY, DEFAULT_SETTINGS, build_forecast_dataset,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--ingested-dir", type=Path, default=INGESTED_DIR)
    parser.add_argument("--sample-path", type=Path, default=PROJECT_ROOT/"config/research_sample.json")
    parser.add_argument("--archive", action="store_true", help="Also write a ZIP containing the manifest's exact output set")
    args = vars(parser.parse_args())
    archive = args.pop("archive")
    manifest = build_forecast_dataset(**args)
    print(f"Saved {len(manifest['outputs'])} hashed outputs to {args['output_dir']}")
    print(f"{manifest['monthly_rows']:,} rows; {len(manifest['local_features'])} local + "
          f"{len(manifest['global_features'])} shared predictors")
    print("X_local:", manifest["array_shapes"]["X_local"], "Y:", manifest["array_shapes"]["Y"])
    if archive:
        output = args["output_dir"]
        path = output.with_suffix(".zip")
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            for name in sorted([*manifest["outputs"], "manifest.json"]):
                bundle.write(output/name, arcname=f"{output.name}/{name}")
        print("Shareable archive:", path)


if __name__ == "__main__":
    main()
