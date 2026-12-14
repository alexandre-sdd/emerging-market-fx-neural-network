"""Rebuild the saved display and capture forecasts from an isolated notebook execution."""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path


HEADLINE_CELL = 47
BENCHMARK_CELL = 49
MODEL_NAMES = (
    "Ridge", "NN 8 + early stop", "NN 16-8 + early stop",
    "NN 16-8-4 + early stop", "NN 32-16-8 + early stop",
    "NN 16-8-4 + stronger penalty", "XGBoost", "XGBoost (depth 2)",
)
BENCHMARK_NAMES = ("AR(1)", "Taylor (simplified)", "Elastic net (pooled)")
SPLITS = ("train", "val", "test")
SPLIT_COLUMNS = {"train": "tr", "val": "va", "test": "te"}
HEADLINE = "All 39 currencies"
BENCHMARK = "Benchmarks against the random walk"
NUMBER = r"[+-]?\d+\.\d+"


def stream(cell):
    return "".join(
        "".join(output.get("text", []))
        for output in cell["outputs"]
        if output["output_type"] == "stream" and output.get("name") == "stdout"
    )


def table(s, heading, models):
    body = s.split(heading, 1)[1].split("\n\n", 1)[0]
    fields = ("n", "val_pos", "test_pos", "both_pos", "mean_train", "mean_val", "mean_test")
    return {
        model: dict(zip(fields, re.search(
            rf"^{re.escape(model)}\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})$",
            body, re.MULTILINE,
        ).groups(), strict=True))
        for model in models
    }


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rebuild_saved(source, output_dir):
    cells = json.loads(source.read_text())["cells"]
    saved = stream(cells[HEADLINE_CELL])
    displayed = table(saved, HEADLINE, MODEL_NAMES)
    benchmarks = table(stream(cells[BENCHMARK_CELL]), BENCHMARK, BENCHMARK_NAMES)
    per_currency = []
    display_body = saved.split("Per currency, by model", 1)[1]
    group = None
    for line in display_body.splitlines():
        match = re.match(r"^(?:([0-3]))?\s+([A-Z]{3})\s+\S+\s+(.*)$", line)
        if not match:
            continue
        group_marker, currency, values = match.groups()
        if group_marker is not None:
            group = int(group_marker)
        if group is None:
            raise ValueError("Currency row found before its group")
        metrics = values.split()
        if len(metrics) != 2 * len(MODEL_NAMES):
            raise ValueError(f"Unexpected saved row for {currency}: {values}")
        for model, val, test in zip(MODEL_NAMES, metrics[::2], metrics[1::2], strict=True):
            per_currency.append(dict(group=group, currency=currency, model=model,
                                     val_r2=val, test_r2=test))
    if len(per_currency) != 50 * len(MODEL_NAMES):
        raise ValueError(f"Unexpected count of printed per-currency medians: {len(per_currency)}")
    write_csv(output_dir / "saved-currency-window-medians.csv", per_currency)
    audit = []
    for model, row in displayed.items():
        selected = [r for r in per_currency if r["model"] == model and r["group"] != 3]
        if len({r["currency"] for r in selected}) != int(row["n"]):
            raise ValueError(f"Unexpected all-currency coverage for {model}")
        val = [float(r["val_r2"]) for r in selected]
        test = [float(r["test_r2"]) for r in selected]
        result = {"model": model, **row}
        for split, scores in (("val", val), ("test", test)):
            printed = float(row[f"mean_{split}"])
            recomputed = sum(scores) / len(scores)
            delta = recomputed - printed
            if abs(delta) > 0.001 + 1e-12:
                raise ValueError(f"Rounded {split} medians fail the display consistency check: {model}")
            result.update({
                f"{split}_mean_from_rounded_medians": f"{recomputed:.9f}",
                f"{split}_delta_from_display": f"{delta:.9f}",
                f"{split}_strict_positive_from_rounded_medians": sum(x > 0 for x in scores),
                f"{split}_rounded_to_zero": scores.count(0),
            })
        result["both_strict_positive_from_rounded_medians"] = sum(
            a > 0 and b > 0 for a, b in zip(val, test, strict=True)
        )
        audit.append(result)
    write_csv(output_dir / "saved-headline-display-check.csv", audit)
    write_csv(output_dir / "saved-benchmark-display.csv",
              [{"model": model, **row} for model, row in benchmarks.items()])


# The following helpers execute inside the notebook's own kernel.
def capture_live_inputs(destination, monthly_fx_log, panels, feature_names, registry):
    import pandas as pd

    periods = monthly_fx_log.index.astype(str)
    parts = []
    for currency, panel in panels.items():
        features = registry(currency)
        values = {feature: features[feature].reindex(monthly_fx_log.index).to_numpy()
                  if feature in features else float("nan") for feature in feature_names}
        parts.append(pd.DataFrame(dict(
            currency=currency, origin=periods, fx_log_level=monthly_fx_log[currency].to_numpy(),
            actual_log_change=panel["y"], valid_target=panel["base"], **values,
        )))
    pd.concat(parts, ignore_index=True).to_parquet(destination, index=False)


def capture_forecasts(frames, section, model, group, currency, window, split, mask,
                      months, horizon, nominal_masks, raw, actual, forecast, train_mask, scaled):
    import numpy as np
    import pandas as pd

    clip_low, clip_high = np.percentile(raw[train_mask], [1, 99])
    scale = np.clip(raw[train_mask], clip_low, clip_high).std()
    positions = np.flatnonzero(mask)
    origin = months[positions]
    window_bounds = {
        f"{split_name}_nominal_{edge}": str(months[nominal_masks[key]][idx])
        for split_name, key in SPLIT_COLUMNS.items()
        for edge, idx in (("start", 0), ("end", -1))
    }
    frames.append(pd.DataFrame(dict(
        section=section, model=model, group=group, currency=currency, window=window,
        horizon_months=horizon, split=split, forecast_origin=origin.astype(str),
        target_month=(origin + horizon).astype(str),
        actual_log_change=raw[positions], actual_scaled_clipped=actual,
        forecast_scaled=forecast, forecast_log_change=forecast * scale,
        random_walk_scaled=0.0, training_mean_scaled=scaled[train_mask].mean(),
        target_clip_low=clip_low, target_clip_high=clip_high, target_scale=scale,
        **window_bounds,
    )))


def finalize_forecasts(frames, output_dir):
    import numpy as np
    import pandas as pd

    forecasts = pd.concat(frames, ignore_index=True)
    match = ["currency", "window", "horizon_months", "split", "forecast_origin"]
    key = ["section", "model", "group", *match]
    if forecasts.duplicated(key).any():
        raise ValueError("Duplicate forecast keys")
    for actual_col in ("actual_log_change", "actual_scaled_clipped"):
        if forecasts.groupby(match, sort=False)[actual_col].nunique().gt(1).any():
            raise ValueError(f"Models have different {actual_col} on matching currency/origin/window keys")
    for model, column in zip(BENCHMARK_NAMES, ("ar1", "taylor", "elastic_net"), strict=True):
        bench = forecasts.loc[(forecasts.section == "benchmarks") & (forecasts.model == model),
                              [*match, "forecast_scaled"]]
        forecasts = forecasts.merge(bench.rename(columns={"forecast_scaled": f"{column}_scaled"}),
                                    on=match, how="left", validate="many_to_one")
    forecasts.to_parquet(output_dir / "forecasts.parquet", index=False)
    selected = forecasts[(forecasts.section == "primary") & (forecasts.group != 3)].copy()
    selected["sse"] = np.square(selected.actual_scaled_clipped - selected.forecast_scaled)
    selected["rw_sse"] = np.square(selected.actual_scaled_clipped)
    totals = selected.groupby(["window", "model", "currency", "split"])[["sse", "rw_sse"]].sum()
    currency_medians = (1 - totals.sse / totals.rw_sse).groupby(
        ["model", "currency", "split"]
    ).median().unstack("split")
    currency_medians.to_csv(output_dir / "fresh-currency-window-medians.csv")
    currency_medians["val_pos"] = currency_medians.val > 0
    currency_medians["test_pos"] = currency_medians.test > 0
    currency_medians["both_pos"] = currency_medians.val_pos & currency_medians.test_pos
    rebuilt = currency_medians.groupby("model").agg(
        n=("test", "size"), val_pos=("val_pos", "sum"), test_pos=("test_pos", "sum"),
        both_pos=("both_pos", "sum"), mean_train=("train", "mean"), mean_val=("val", "mean"),
        mean_test=("test", "mean"),
    ).reindex(MODEL_NAMES)
    rebuilt.to_csv(output_dir / "fresh-headline-from-forecasts.csv")
    return rebuilt


def instrument(cell, expected, capture):
    if cell.source.count(expected) != 1:
        raise ValueError(f"Forecast anchor missing or ambiguous in notebook cell {cell.id}")
    cell.source = cell.source.replace(expected, expected + "\n" + capture)


def execute(checkout, output_dir, export, transport, timeout):
    import nbformat
    from jupyter_client import AsyncKernelManager
    from nbclient import NotebookClient

    source = checkout / "notebooks/3mo_fx_results.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    if export:
        setup = (
            "import runpy as _handoff_runpy\n"
            f"_handoff = _handoff_runpy.run_path({str(Path(__file__).resolve())!r})\n"
            "_handoff_frames = []\n"
        )
        notebook.cells[28].source += (
            "\n" + setup
            + '_handoff["capture_live_inputs"](Path('
            + repr(str(output_dir / "live-input-feature-panel.parquet"))
            + "), lfx, data, CANDS, registry)\n"
        )
        model_capture = ' ' * 20 + (
            '_handoff["capture_forecasts"](_handoff_frames, "primary", name, g, c, label, '
            'k_, m_, lfx.index, HH, tm, data[c]["y"], yy, p, t_, ys)'
        )
        instrument(notebook.cells[HEADLINE_CELL],
                   '                    yy = ys[m_]; p = f(Xs[m_][:, cols]); r[f"{k_}_r2"] = 1 - ((yy - p) ** 2).sum() / ((yy - mus[c]) ** 2).sum()',
                   model_capture)
        benchmark_capture = ' ' * 16 + (
            '_handoff["capture_forecasts"](_handoff_frames, "benchmarks", name, grp_of[c], c, '
            'label, k_, mm, lfx.index, HH, tm, data[c]["y"], yy, p, t_, ys)'
        )
        notebook.cells[HEADLINE_CELL].source += (
            '\n_handoff["finalize_forecasts"](_handoff_frames, Path('
            f"{str(output_dir)!r}))\n"
        )
        instrument(notebook.cells[BENCHMARK_CELL],
                   "                yy, p = ys[mm], f(mm)", benchmark_capture)
        notebook.cells[BENCHMARK_CELL].source += (
            '\n_handoff["finalize_forecasts"](_handoff_frames, Path('
            f"{str(output_dir)!r}))\n"
        )
    start = time.monotonic()
    timings = {}

    def beginning(cell, cell_index):
        if cell.cell_type == "code":
            timings[cell_index] = time.monotonic()
            print(f"start {cell_index} [{cell.id}] {timings[cell_index] - start:.2f}s", flush=True)

    def finished(cell, cell_index, execute_reply):
        duration = time.monotonic() - timings[cell_index]
        print(f"end {cell_index} {execute_reply['content']['status']} {duration:.2f}s", flush=True)

    os.environ["FX_ROOT"] = str(checkout)
    manager = AsyncKernelManager(kernel_name="python3")
    if transport == "ipc":
        manager.transport = transport
        manager.ip = str(checkout.parent / "kernel")
    print(f"FX_ROOT={checkout} kernel argv={manager.kernel_spec.argv}", flush=True)
    client = NotebookClient(notebook, km=manager, timeout=timeout, record_timing=True,
                            on_cell_start=beginning, on_cell_executed=finished)
    try:
        client.execute(cwd=str(checkout))
    finally:
        nbformat.write(notebook, output_dir / "executed.ipynb")
        print(f"Total kernel elapsed {time.monotonic() - start:.2f}s", flush=True)
        if stream(notebook.cells[HEADLINE_CELL]).find(HEADLINE) >= 0:
            compare_headline(notebook, source, output_dir, export)


def compare_headline(notebook, source, output_dir, export):
    import nbformat

    regenerated = table(stream(notebook.cells[HEADLINE_CELL]), HEADLINE, MODEL_NAMES)
    original = table(stream(nbformat.read(source, as_version=4).cells[HEADLINE_CELL]),
                     HEADLINE, MODEL_NAMES)
    write_csv(output_dir / "fresh-vs-saved-headline.csv", [
        {"model": model, "measure": field, "fresh": value, "saved": original[model][field],
         "delta": float(value) - float(original[model][field])}
        for model, row in regenerated.items() for field, value in row.items()
    ])
    if export:
        with (output_dir / "fresh-headline-from-forecasts.csv").open() as f:
            for row in csv.DictReader(f):
                model = row.pop("model")
                for field, value in row.items():
                    if abs(float(value) - float(regenerated[model][field])) > 0.0005 + 1e-8:
                        raise ValueError(f"Export does not reproduce fresh display: {model} {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rebuild-saved", "execute"))
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--transport", choices=("tcp", "ipc"), default="tcp")
    parser.add_argument("--timeout", type=int, default=900, help="Per-cell timeout in seconds")
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "rebuild-saved":
        rebuild_saved(checkout / "notebooks/3mo_fx_results.ipynb", output_dir)
    else:
        execute(checkout, output_dir, args.export, args.transport, args.timeout)


if __name__ == "__main__":
    main()
