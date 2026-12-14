"""Compare regenerated three-month results against the checked-in report figures."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parent
records = []


def table(experiment: str, filename: str) -> tuple[Path, list[dict[str, str]]]:
    for run in ("full", "quick"):
        path = Path(run) / experiment / filename
        if (root / path).is_file():
            with (root / path).open(newline="") as source:
                return path, list(csv.DictReader(source))
    raise FileNotFoundError(f"{experiment}/{filename}")


def get(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    matches = [row for row in rows if all(row[key] == value for key, value in criteria.items())]
    (row,) = matches
    return row


def add(name: str, path: Path, row: dict[str, str], column: str,
        reported: str, source: str, period: str) -> None:
    value = float(row[column])
    saved = float(reported)
    records.append({
        "result": name, "period": period, "horizon_months": 3, "scored_currencies": 34,
        "source": source, "artifact": path.as_posix(), "metric": column,
        "expected_reported": reported, "reproduced": value, "difference": value - saved,
        "matches_reported_precision": f"{value:.{len(reported.partition('.')[2])}f}" == reported,
    })


readme = "study README"
older = "older client synthesis"
detail = "detailed client section"
late = "2010-01 to 2026-05"
early = "2004-01 to 2009-12"

path, rows = table("frozen_screen", "summary.csv")
for block, saved in (("party control", "18.4"), ("Fed stance", "13.2"), ("all political", "19.3")):
    name = f"A + {block}"
    add(name, path, get(rows, horizon="3", sample="34 currencies", model=name),
        "gain_pp", saved, detail, "2023-01 to 2026-05")

path, rows = table("robustness", "summary.csv")
for block, saved in (("party control", "-3.9"), ("uncertainty", "-1.8"), ("Fed stance", "3.1")):
    row = get(rows, block=block, horizon="3")
    add(f"{block} · Original grid", path, row, "gain_without5_pp", saved, readme, late)
    if block == "Fed stance":
        add("Fed stance · Original grid", path, row, "cw_p", "0.008", readme, late)
        add("Fed stance · Original grid", path, row, "cw_p_holm", "0.09", readme, late)
        if path.parts[0] == "full":
            add("Fed stance · Original grid", path, row, "placebo_p", "0.03", detail, late)

path, rows = table("null_diagnostics", "penalty_grid.csv")
for block, saved in (("party control", "-2.8"), ("uncertainty", "-1.2"), ("Fed stance", "3.2")):
    row = get(rows, grid="wide", model=block)
    add(f"{block} · Wide grid", path, row, "gain_pp", saved, f"{readme} and {older}", late)
    if block == "Fed stance":
        add("Fed stance · Wide grid", path, row, "cw_p", "0.003", detail, late)

path, rows = table("fed_confirmation", "summary.csv")
for grid, gain, p in (("original", "-8.9", "0.90"), ("wide", "-1.2", "0.29")):
    row = get(rows, grid=grid, horizon="3", sample="34 currencies", window="2004-2009 (confirmation)")
    add(f"Fed stance · {grid.title()} grid", path, row, "gain_pp", gain,
        readme if grid == "original" else f"{readme} and {older}", early)
    add(f"Fed stance · {grid.title()} grid", path, row, "cw_p", p, detail, early)

path, rows = table("fed_following", "summary.csv")
for period, saved, origins in (("2010-2026", "-0.03", late), ("2004-2009", "-0.12", early)):
    row = get(rows, period=period, horizon="3", sample="34 currencies")
    add("Follow the Fed · Original grid", path, row, "gain_pp", saved, readme, origins)

path, rows = table("interactions_timing", "interactions.csv")
row = get(rows, block="Fed stance + interactions")
add("Fed stance + interactions", path, row, "gain_2010_2026_pp", "4.5", readme, late)
add("Fed stance + interactions", path, row, "cw_p_holm", "0.002", readme, late)
add("Fed stance + interactions", path, row, "gain_2004_2009_pp", "0.5", readme, early)
add("Fed stance + interactions", path, row, "cw_p_2004_2009", "0.20", readme, early)

path, rows = table("interactions_timing", "timing.csv")
row = get(rows, timing="no lag (upper bound)", horizon="3", block="Fed stance")
add("Fed stance · No lag diagnostic", path, row, "gain_pp", "0.3", detail, late)

with (root / "comparison.csv").open("w", newline="") as target:
    writer = csv.DictWriter(target, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
