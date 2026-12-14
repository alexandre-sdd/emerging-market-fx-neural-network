"""Run the retained FX workflows with checked inputs and separate audit outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/final_submission"
CORE = DOCS / "prompt2/core"
FED = DOCS / "prompt2/nicolas"
CLUSTERS = DOCS / "prompt2/nicole"
BIS = Path("data/ingested/observations.parquet")
BUNDLE = Path("reports/forecasting/neural_project_2026-12-01")
HEADLINE = "04286c94c116f2d86ab51d82f1da6720b020dadf1faf81590f8011e5f255e6f5"


def run(*args, stdout=None):
    """Use this interpreter and the checkout's package for each original command."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=stdout, check=True)


def verify(path, digest):
    """Reject missing files and wrong vintages before invoking a study runner."""
    if not path.is_file():
        raise SystemExit(f"Missing {path}. See docs/final_submission/REPRODUCTION.md for access.")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise SystemExit(f"SHA-256 mismatch for {path}. Expected {digest}, got {actual}.")


def stage(source, destination, digest):
    """Reuse only a byte-identical local input. Never replace data in the checkout."""
    verify(source, digest)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    verify(destination, digest)


def check_cache(archive, hashes):
    """Check the tracked hash inventory before reading the archived manifest."""
    cache = archive / BUNDLE.name
    if cache.resolve() == (ROOT / BUNDLE).resolve():
        raise SystemExit("Keep the archive outside the runner output directory.")
    for name, digest in hashes.items():
        if name == BIS.as_posix():
            verify(archive / BIS.name, digest)
            continue
        folder = ROOT if Path(name).parts[0] in {"src", "config", "scripts"} else cache
        verify(folder / name, digest)


def check_list(base, inventory):
    for line in inventory.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        verify(base / name, digest)


def core_run(action, archive, out, hashes):
    """Prepare, audit the original predictions, or fit from scratch and compare."""
    fresh = ROOT / BUNDLE
    cache = archive / BUNDLE.name
    if action == "refit" and fresh.exists():
        raise SystemExit(f"Refusing to resume {fresh}. Use a fresh checkout for a new fit.")
    compare = action == "refit" and cache.exists()
    if action in {"verify", "rescore"} or compare:
        check_cache(archive, hashes)
    if action == "verify":
        print("BIS, source, config and archived core payload hashes match.")
        return
    if fresh.exists() and not (fresh / "prepared.json").is_file():
        raise SystemExit(f"Unexpected existing output at {fresh}. Use a clean checkout.")
    stage(archive / BIS.name, ROOT / BIS, hashes[BIS.as_posix()])
    runner = "scripts/run_neural_project.py"
    if action == "refit":
        run(runner)
    else:
        run(runner, "--prepare")
    for name in ("inputs.parquet", "fx_masked.parquet", "scored_support.csv", "coverage.csv"):
        verify(fresh / name, hashes[name])
    if action == "prepare":
        print(f"Verified prepared files in {fresh}")
        return
    out.mkdir(parents=True)
    run(CORE / "rescore.py", ROOT, cache if action == "rescore" else fresh, out)
    if action == "rescore":
        if json.loads((out / "verified_hashes.json").read_text()) != hashes:
            raise SystemExit("Archive inventory differs from the recorded audit.")
    elif compare:
        run(DOCS / "compare_refit.py", cache, fresh, out)
    else:
        print("No reference cache supplied. Skipped the forecast-level comparison.")
    verify(out / "headline_six_cases.csv", HEADLINE)
    print(f"All 48 headline scores match the archived table exactly. Results in {out}")


def fed_run(archive, out):
    """Check dated inputs, features, support, confirmation and interaction results."""
    indices = json.loads((FED / "inputs-external.json").read_text())
    raw = ROOT / "data/raw"
    for name, info in indices.items():
        stage(archive / info["file"], raw / name / info["file"], info["sha256"])
    # The historical feature builder writes to fixed paths in its checkout.
    generated = [raw / "external_manifest.json", ROOT / "data/external"]
    generated.extend(raw / name / f"{name}_monthly.csv" for name in indices)
    for path in generated:
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}. Use a fresh Fed checkout.")
    run(FED / "convert_downloaded_indices.py")
    for name, info in indices.items():
        verify(raw / name / f"{name}_monthly.csv", info["converted_sha256"])
    run("scripts/build_us_political_features.py")
    check_list(ROOT, FED / "feature-sha256.txt")
    out.mkdir(parents=True)
    run(FED / "sample_coverage.py", out)
    run("scripts/run_us_politics.py", "fed_confirmation", "interactions_timing",
        "--workers", "6", "--output-dir", out)
    check_list(out, DOCS / "fed-results.sha256")
    print(f"Four feature files and six Fed results match the December checksums. Results in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "verify", "prepare", "rescore", "refit",
                                           "clusters", "fed"))
    parser.add_argument("archive", nargs="?", type=Path, help="Approved input directory")
    args = parser.parse_args()
    if args.action == "smoke":
        run("-m", "pytest", "-q", "tests/test_core_backtest.py")
        return
    if not args.archive:
        parser.error("Supply the approved archive directory after the command.")
    archive = args.archive.resolve()
    out = ROOT / "output/submission" / args.action
    if out.exists():
        raise SystemExit(f"Preserving existing results at {out}. Use a fresh checkout.")
    hashes = json.loads((CORE / "verified_hashes.json").read_text())
    if args.action in {"fed", "clusters"}:
        stage(archive / BIS.name, ROOT / BIS, hashes[BIS.as_posix()])
    if args.action == "fed":
        fed_run(archive, out)
    elif args.action == "clusters":
        out.mkdir(parents=True)
        result = out / "cluster-provenance.json"
        with result.open("x") as stream:
            run(CLUSTERS / "check_cluster_provenance.py", stdout=stream)
        if json.loads(result.read_text()) != json.loads((CLUSTERS / result.name).read_text()):
            raise SystemExit("Cluster reconstruction differs from the historical assignments.")
        print(f"All 39 memberships match. See {result}")
    else:
        core_run(args.action, archive, out, hashes)


if __name__ == "__main__":
    main()
