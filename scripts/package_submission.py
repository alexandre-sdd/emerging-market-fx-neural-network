"""Build a local source-only ZIP of the retained workflows from a Git commit."""

from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
# Keep original paths. The fitted manifests bind specific filenames and file bytes.
PATHS = """
.gitignore README.md requirements.txt requirements/fed.txt requirements/research.txt pyproject.toml
config/neural_project.json config/research_sample.json config/clustering_handoff.json
config/deep_neural.json config/us_politics.json config/clustering_exogenous.json
scripts/submission.py scripts/run_neural_project.py scripts/analyze_neural_project.py
scripts/build_us_political_features.py scripts/run_us_politics.py scripts/process_data.py
notebooks/3mo_fx_results.ipynb
tests/test_submission.py tests/test_core_backtest.py tests/test_core_benchmarks.py
tests/test_core_inference.py tests/test_compact_networks.py tests/test_neural_analysis.py
tests/test_neural_dataset.py tests/test_neural_panel.py tests/test_us_politics.py
docs/us_politics/fed_stance_confirmation_protocol.md docs/us_politics/interactions_timing_protocol.md
docs/final_submission/REPRODUCTION.md docs/final_submission/compare_refit.py
docs/final_submission/refit-check.txt docs/final_submission/fed-results.sha256
docs/final_submission/prompt2/core/bis_snapshot.json docs/final_submission/prompt2/core/environment.txt
docs/final_submission/prompt2/core/verified_hashes.json docs/final_submission/prompt2/core/rescore.py
docs/final_submission/prompt2/nicole/check_cluster_provenance.py
docs/final_submission/prompt2/nicole/cluster-provenance.json
docs/final_submission/prompt2/nicolas/inputs-external.json
docs/final_submission/prompt2/nicolas/feature-sha256.txt
docs/final_submission/prompt2/nicolas/convert_downloaded_indices.py
docs/final_submission/prompt2/nicolas/sample_coverage.py
""".split()


def git(*args):
    """Read the committed tree without including local runs or uncommitted edits."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    revision = git("rev-parse", "HEAD")
    modules = git("ls-tree", "-r", "--name-only", revision, "--", "src").splitlines()
    files = PATHS + [name for name in modules if name.endswith(".py")]
    target = ROOT / "output" / f"fx-source-{revision[:12]}.zip"
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as stream:
        subprocess.run(["git", "archive", "--format=zip", "--prefix=fx-submission/",
                        revision, "--", *files], cwd=ROOT, stdout=stream, check=True)
    with ZipFile(target) as archive:
        names = {name for name in archive.namelist() if not name.endswith("/")}
        if names != {"fx-submission/" + name for name in files} or archive.testzip():
            raise SystemExit("Package validation failed. Do not use this ZIP.")
    print(f"Packaged {len(files)} committed files at {revision} in {target}")


if __name__ == "__main__":
    main()
