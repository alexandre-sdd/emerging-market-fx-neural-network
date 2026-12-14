#!/bin/sh
set -eu

lane_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
workspace=$(cat "$lane_dir/workspace.txt")
export XDG_CACHE_HOME="$workspace/cache"
export XDG_CONFIG_HOME="$workspace/config"
export JUPYTER_CONFIG_DIR="$workspace/jupyter"
export JUPYTER_RUNTIME_DIR="$workspace/runtime"
export JUPYTER_PATH="$workspace/venv/share/jupyter"
export IPYTHONDIR="$workspace/ipython"
export MPLCONFIGDIR="$workspace/mpl"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/time -p "$workspace/venv/bin/python" "$lane_dir/notebook_handoff.py" \
    execute "$workspace/checkout" "$workspace/export-run" --export "$@"
