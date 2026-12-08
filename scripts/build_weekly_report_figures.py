"""Build the 16 November weekly report figure from verified saved evidence."""

from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"docs/reports/assets"
STEM = "weekly_progress_2026-11-16"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    case = ROOT/"reports/clustering/context/chf_eur"
    context = ROOT/"reports/clustering/context"
    dataset = ROOT/"data/processed/forecast_dataset_v1"
    inputs = []
    for folder, names in ((case, ("monthly.csv", "episodes.csv", "window_exits.csv")),
                           (context, ("forecast_summary.csv",)),
                           (dataset, ("sequence_counts.csv", "feature_dictionary.csv", "validation.json"))):
        manifest = json.loads((folder/"manifest.json").read_text())
        for name in names:
            path = folder/name
            if sha256(path) != manifest["outputs"][name]:
                raise ValueError(f"Saved report evidence does not match its manifest: {path}")
            inputs.append(path)
        inputs.append(folder/"manifest.json")

    monthly = pd.read_csv(case/"monthly.csv").set_index("origin_month")
    shown = monthly.loc["2010-01":"2022-12"].copy()
    dates = pd.to_datetime(shown.index)+pd.offsets.MonthEnd(0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#293e4d", "text.color": "#293e4d",
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25]}, layout="constrained")
    start, end = pd.Timestamp("2011-09-06"), pd.Timestamp("2015-01-15")
    for ax in axes:
        ax.axvspan(start, end, color="#d8e9e4", alpha=.65)
        ax.axvline(end, color="#a25536", lw=1, linestyle="--")
        ax.grid(axis="y", color="#e6eaed", linewidth=.7)
        ax.set_axisbelow(True)
    axes[0].plot(dates, shown.chf_per_eur, color="#225e79", lw=1.6)
    axes[0].plot([start, end], [1.2, 1.2], color="#a25536", lw=1.4, linestyle="--")
    axes[0].set_ylabel("CHF per EUR")
    axes[0].set_ylim(.9, 1.55)
    axes[0].set_title("CHF/EUR: an announced floor, a break, and later co-movement", loc="left", pad=16)
    axes[0].annotate("CHF 1.20 floor\nintroduced 6 Sep 2011", (start, 1.21),
                      xytext=(pd.Timestamp("2010-03-01"), 1.47),
                      arrowprops={"arrowstyle": "-", "color": "#667b88"}, fontsize=9)
    axes[0].annotate("Floor discontinued\n15 Jan 2015", (end, 1.03),
                      xytext=(pd.Timestamp("2015-07-01"), 1.39),
                      arrowprops={"arrowstyle": "-", "color": "#667b88"}, fontsize=9)
    axes[1].plot(dates, shown.corr_9m_raw, color="#225e79", lw=1.8, label="Raw returns")
    axes[1].plot(dates, shown.corr_9m_median_adjusted, color="#b47637", lw=1.2,
                 alpha=.85, label="Median-adjusted returns")
    axes[1].axhline(0, color="#aab5bc", lw=.8)
    axes[1].set_ylabel("Nine-month return correlation")
    axes[1].set_ylim(-1.06, 1.12)
    axes[1].set_yticks([-1, -.5, 0, .5, 1])
    axes[1].annotate("Oct 2015: January shock\nleaves the nine-month window",
                      (pd.Timestamp("2015-10-31"), monthly.loc["2015-10", "corr_9m_raw"]),
                      xytext=(pd.Timestamp("2016-02-01"), -.68),
                      arrowprops={"arrowstyle": "-", "color": "#667b88"}, fontsize=9)
    axes[1].annotate("2021 raw mean: 0.926\nwithout the floor",
                      (pd.Timestamp("2021-06-30"), monthly.loc["2021-06", "corr_9m_raw"]),
                      xytext=(pd.Timestamp("2019-03-01"), -.63),
                      arrowprops={"arrowstyle": "-", "color": "#667b88"}, fontsize=9)
    axes[1].legend(loc="lower left", frameon=False, fontsize=9)
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].set_xlim(pd.Timestamp("2010-01-01"), pd.Timestamp("2022-12-31"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    png = OUTPUT/f"{STEM}_chf_eur.png"
    svg = OUTPUT/f"{STEM}_chf_eur.svg"
    fig.savefig(png, dpi=180)
    fig.savefig(svg)
    plt.close(fig)

    summary = pd.read_csv(context/"forecast_summary.csv")
    primary = summary.loc[summary.window.eq(9) & summary.return_view.eq("raw")]
    sensitivity = summary.loc[summary.return_view.eq("raw") & summary.model.eq("B_correlation")]
    meta = json.loads((dataset/"manifest.json").read_text())
    counts = pd.read_csv(dataset/"sequence_counts.csv")
    counts = counts.loc[counts.method.eq("all") & counts.view.eq("context")]
    evidence = {
        "report_week_start": "2026-11-16",
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "primary_screen": primary.to_dict(orient="records"),
        "raw_correlation_sensitivity": sensitivity.to_dict(orient="records"),
        "chf_eur_episodes": pd.read_csv(case/"episodes.csv").to_dict(orient="records"),
        "chf_eur_selected_months": monthly.loc[["2014-12", "2015-01", "2015-09", "2015-10"]].to_dict(orient="index"),
        "dataset": {k: meta[k] for k in ("dataset_version", "months", "monthly_rows", "array_shapes")},
        "sequence_counts": counts[["horizon", "split", "usable_origins"]].to_dict(orient="records"),
        "figure_sha256": {p.name: sha256(p) for p in (png, svg)},
    }
    # Diagnostic columns contain unavailable cells; emit JSON null rather than NaN.
    evidence_path = OUTPUT/f"{STEM}_evidence.json"
    evidence_path.write_text(pd.Series(evidence).to_json(indent=2)+"\n")
    print("Saved", png.relative_to(ROOT))
    print("Saved", svg.relative_to(ROOT))
    print("Saved", evidence_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
