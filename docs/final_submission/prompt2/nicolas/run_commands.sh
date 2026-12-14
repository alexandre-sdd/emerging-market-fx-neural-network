#!/bin/sh
set -eu

lane_out=$(cd "$(dirname "$0")" && pwd)
trial_dir=$(cat "$lane_out/workspace.txt")
cd "$trial_dir/checkout"
python="$trial_dir/clean-env/bin/python"
export PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

timed() {
    log="$1"
    shift
    printf '%s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ') $*" > "$lane_out/$log.log"
    PYTHONUNBUFFERED=1 /usr/bin/time -p "$@" >> "$lane_out/$log.log" 2>&1
}

case "$1" in
    test)
        "$python" -VV > "$lane_out/python.txt"
        "$python" -m pip freeze --exclude-editable > "$lane_out/package-versions.txt"
        timed focused-tests "$python" -m pytest -q tests/test_us_politics.py
        ;;
    build)
        timed convert-indices "$python" "$lane_out/convert_downloaded_indices.py"
        cp data/raw/external_manifest.json "$lane_out/inputs-external.json"
        timed build-features "$python" scripts/build_us_political_features.py
        shasum -a 256 data/external/*.csv > "$lane_out/feature-sha256.txt"
        ;;
    quick)
        timed quick "$python" scripts/run_us_politics.py --quick --workers 3 --output-dir "$lane_out/quick"
        ;;
    full)
        timed full-fed-and-interactions "$python" scripts/run_us_politics.py fed_confirmation interactions_timing --workers 6 --output-dir "$lane_out/full"
        ;;
    robustness)
        timed robustness "$python" scripts/run_us_politics.py robustness --workers 6 --output-dir "$lane_out/full"
        ;;
esac
