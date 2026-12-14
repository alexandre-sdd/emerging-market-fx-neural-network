"""Summarize execution evidence while leaving source and derived rows in the lane workspace."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
workspace = Path((out / "workspace.txt").read_text().strip())
helpers = runpy.run_path(str(out / "notebook_handoff.py"))
source = workspace / "checkout/notebooks/3mo_fx_results.ipynb"
saved = json.loads(source.read_text())["cells"]
with (out / "live-run-evidence.txt").open("w") as report:
    for which, log, path in (
        ("Original", "notebook-escalated.log", workspace / "executed-tcp.ipynb"),
        ("Export", "notebook-export.log", workspace / "export-run/executed.ipynb"),
        ("Thread-limited", "notebook-thread-limited.log", workspace / "thread-limited-run/executed.ipynb"),
    ):
        print(which, str(path), file=report)
        src = (out / log).read_text()
        print("\n".join(src.splitlines()[-6:]), file=report)
        if not path.exists():
            continue
        cells = json.loads(path.read_text())["cells"]
        for n in [6, 7, 8, 19, 20, 23, 28, 39, 41, 47, 49, 51]:
            cell = cells[n]
            if cell["execution_count"] is None:
                continue
            print(f"Cell {n} [{cell['id']}]", file=report)
            if n in (47, 49):
                headline = n == 47
                heading = helpers["HEADLINE" if headline else "BENCHMARK"]
                models = helpers["MODEL_NAMES" if headline else "BENCHMARK_NAMES"]
                cell_output = helpers["stream"](cell)
                if heading not in cell_output:
                    print("Table missing", file=report)
                    continue
                fresh = helpers["table"](cell_output, heading, models)
                reference = helpers["table"](helpers["stream"](saved[n]), heading, models)
                section = "headline" if headline else "benchmarks"
                helpers["write_csv"](out / f"fresh-{which.lower()}-{section}-vs-saved.csv", [
                    {"model": model, "measure": field, "fresh": value, "saved": reference[model][field],
                     "delta": f"{float(value) - float(reference[model][field]):.6f}"}
                    for model, row in fresh.items() for field, value in row.items()
                ])
                print(fresh, file=report)
            else:
                for result in cell["outputs"]:
                    if result["output_type"] == "stream":
                        print("".join(result["text"]), file=report)
                    elif result["output_type"] == "error":
                        print(result["ename"], result["evalue"], file=report)
        print(file=report)

with (out / "output-hashes.txt").open("w") as report:
    paths = [
        workspace / "checkout/notebooks/3mo_fx_results.ipynb",
        workspace / "executed-tcp.ipynb",
        *sorted((workspace / "export-run").glob("*")),
        *sorted((workspace / "thread-limited-run").glob("*")),
    ]
    for path in paths:
        if path.is_file():
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=report)
