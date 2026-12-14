"""Ensure the executed copy adds output capture to the checked-in source."""

import difflib
import json
import sys
from pathlib import Path

def sources(path):
    return [
        (cell["id"], "".join(cell["source"]).splitlines())
        for cell in json.loads(Path(path).read_text())["cells"]
    ]


original, executed = map(sources, sys.argv[1:])
changes = []
for index, ((source_id, source), (run_id, run)) in enumerate(zip(original, executed, strict=True)):
    assert source_id == run_id
    if source != run:
        changes.append(index)
        delta = list(difflib.unified_diff(source, run, fromfile=f"source cell {index}", tofile=f"executed cell {index}"))
        assert all(not line.startswith("-") or line.startswith("---") for line in delta)
        print("\n".join(line.rstrip("\n") for line in delta))
assert changes == [28, 47, 49]
print(f"All {len(original)} cells preserved in order, and only capture lines added to cells {changes}.")
