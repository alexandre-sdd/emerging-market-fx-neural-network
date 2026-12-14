"""Run the unmodified stock summary with a bounded cache-read diagnostic."""
from pathlib import Path
import faulthandler
import runpy
import sys

script = Path("scripts/run_neural_project.py").resolve()
sys.path.insert(0, str(script.parent))
sys.argv = [str(script), "--summarize"]
import run_neural_project
faulthandler.dump_traceback_later(20, exit=True)
runpy.run_path(str(script), run_name="__main__")
