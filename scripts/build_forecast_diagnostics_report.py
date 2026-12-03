"""Build a detailed Markdown analysis and a two-page visual PDF from saved scores."""

from pathlib import Path
from datetime import datetime, timezone
from xml.sax.saxutils import escape
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from fx_forecasting.evaluation.clustering_handoff import sha256
from run_forecast_diagnostics import progression_gate

PREFIX = "forecast_diagnostics_2026-11-30"
OLD = "J_grouped18_fixed9selection"
POOL = "K_pooled18_reselected"
GROUP = "L_grouped18_reselected"
BLEND = "M_grouped18_mean_blend"
MEAN = "currency_mean"
INK, BLUE, TEAL, ORANGE, GRAY = "#183747", "#2563A6", "#15806B", "#B86030", "#657380"


def paragraph(c, text, x, top, width, size=10, leading=None, bold=False, color=INK):
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    style = ParagraphStyle("block", fontName="Helvetica-Bold" if bold else "Helvetica",
                           fontSize=size, leading=leading or size * 1.35, textColor=colors.HexColor(color))
    p = Paragraph(text, style)
    _, height = p.wrap(width, 1000)
    if top - height < 39:
        raise ValueError("PDF content would overlap the footer")
    p.drawOn(c, x, top - height)
    return top - height


def footer(c, page):
    c.setStrokeColor(colors.HexColor("#DCE5E9")); c.line(40, 36, 572, 36)
    c.setFillColor(colors.HexColor(GRAY)); c.setFont("Helvetica", 7)
    c.drawString(40, 23, "FX research | 30 November 2026 | Historical development evidence")
    c.drawRightString(572, 23, f"{page} / 2")


def table(c, top, columns, rows, widths, row_height=23):
    x = 40
    c.setFillColor(colors.HexColor("#EDF3F6")); c.rect(x, top - row_height, sum(widths), row_height, fill=1, stroke=0)
    for column, width in zip(columns, widths):
        paragraph(c, escape(column), x + 6, top - 5, width - 12, size=8, bold=True)
        x += width
    top -= row_height
    for row in rows:
        x = 40
        for cell, width in zip(row, widths):
            paragraph(c, escape(str(cell)), x + 6, top - 5, width - 12, size=8.5)
            x += width
        c.setStrokeColor(colors.HexColor("#E3E9EC")); c.line(40, top - row_height, 572, top - row_height)
        top -= row_height
    return top


def main():
    bundle = ROOT / "reports/forecasting/forecast_diagnostics_2026-11-30"
    manifest = json.loads((bundle / "manifest.json").read_text())
    for section in ["source_sha256", "implementation_sha256"]:
        for name, digest in manifest[section].items():
            assert sha256(ROOT / name) == digest, name
    for name, digest in manifest["outputs"].items():
        assert sha256(bundle / name) == digest, name
    if "fit_provenance" in manifest:
        provenance = manifest["fit_provenance"]
        assert sha256(bundle / provenance["archived_source"]) == provenance["runner_sha256"]
    assets = ROOT / "docs/reports/assets"
    validation_path = assets / f"{PREFIX}_validation.json"
    validation = json.loads(validation_path.read_text())
    assert validation["failures"] == validation["errors"] == 0
    for name, digest in validation["tested_source_sha256"].items():
        assert sha256(ROOT / name) == digest, name
    aggregate = pd.read_csv(bundle / "aggregate.csv").set_index("model")
    currency = pd.read_csv(bundle / "currency.csv")
    folds = pd.read_csv(bundle / "fold.csv")
    strata = pd.read_csv(bundle / "strata_summary.csv")
    leave_out = pd.read_csv(bundle / "leave_one_currency_out.csv")
    intervals = pd.read_csv(bundle / "paired_differences.csv")
    metadata = json.loads((bundle / "fitted_metadata.json").read_text())
    models = [MEAN, OLD, POOL, GROUP]
    if BLEND in aggregate.index:
        models.append(BLEND)
    labels = {MEAN: "Currency mean", OLD: "18m window, previous selection", POOL: "18m window, reselected pooled",
              GROUP: "18m window, reselected grouped", BLEND: "18m window, grouped + mean blend"}
    wins = {m: int(currency.loc[currency.model.eq(m), "rmse_delta"].lt(0).sum()) for m in models}
    omit = {m: float(leave_out.loc[leave_out.model.eq(m) & leave_out.omitted_currency.eq("ARS"), "rmse_difference_vs_reference"].iloc[0]) for m in models}
    deltas = aggregate.rmse - aggregate.loc[MEAN, "rmse"]
    focus = [OLD, GROUP] + ([BLEND] if BLEND in aggregate.index else [])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.0, 2.6))
    for i, model in enumerate(focus):
        ax.plot([deltas[model], omit[model]], [i, i], color="#CDD6DD", linewidth=2)
        ax.scatter(deltas[model], i, color=BLUE, s=65, zorder=3)
        ax.scatter(omit[model], i, color=ORANGE, s=65, zorder=3)
        ax.annotate(f"{deltas[model]:+.3f}", (deltas[model], i), xytext=(-6, 10), textcoords="offset points", ha="right", color=BLUE)
        ax.annotate(f"{omit[model]:+.3f}", (omit[model], i), xytext=(6, 10), textcoords="offset points", ha="left", color=ORANGE)
    ax.axvline(0, color=GRAY, linestyle="--", alpha=.6)
    ax.set_yticks(range(len(focus)), [labels[m] for m in focus]); ax.invert_yaxis()
    ax.set_ylim(len(focus) - .55, -.6)
    ax.set_xlim(-.04, .065); ax.set_xlabel("RMSE difference versus currency mean; negative is better")
    ax.scatter([], [], color=BLUE, label="All 39 currencies")
    ax.scatter([], [], color=ORANGE, label="Omit Argentina's score (38)")
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, fontsize=8, loc="upper right",
               bbox_to_anchor=(.99, .99), ncol=2)
    ax.grid(axis="x", alpha=.15)
    fig.tight_layout(rect=(0, 0, 1, .84))
    breadth = assets / f"{PREFIX}_concentration.png"
    fig.savefig(breadth, dpi=200, bbox_inches="tight"); plt.close(fig)
    reference_folds = folds.loc[folds.model.eq(MEAN)].set_index("fold").rmse
    matrix = np.array([(folds.loc[folds.model.eq(m)].set_index("fold").rmse - reference_folds).to_numpy() for m in focus])
    scale = max(.04, float(np.abs(matrix).max()))
    fig, ax = plt.subplots(figsize=(8.0, 2.5))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_yticks(range(len(focus)), [labels[m] for m in focus])
    ax.set_xticks([0, 1, 2], ["2017-19", "2020-22", "2023-May 2026"])
    for i in range(len(focus)):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]:+.3f}", ha="center", va="center", color="white" if abs(matrix[i, j]) > .65 * scale else INK, weight="bold")
    ax.tick_params(length=0); ax.set_xlabel("Mean currency RMSE difference versus mean; blue is better")
    fig.colorbar(im, ax=ax, fraction=.025, pad=.03)
    fig.tight_layout()
    period_plot = assets / f"{PREFIX}_periods.png"
    fig.savefig(period_plot, dpi=200, bbox_inches="tight"); plt.close(fig)
    gate = json.loads((bundle / "round1_gate.json").read_text())
    predictions = pd.read_parquet(bundle / "predictions.parquet")
    blend_gate = (progression_gate(predictions, intervals, {**manifest["settings"]["progression_gate"], "candidate": BLEND})
                  if BLEND in aggregate.index else None)
    weights = [r["weight"] for r in metadata if r["model"] == BLEND]
    old_currency = currency.loc[currency.model.eq(OLD)]
    old_best = old_currency.nsmallest(3, "rmse_delta")
    old_worst = old_currency.nlargest(3, "rmse_delta")
    select18 = {r["fit_end"]: r["groups"][0]["selected_features"] for r in json.loads((bundle / "selected_features.json").read_text())}
    select9 = {}
    base = ROOT / manifest["settings"]["base_bundle"]
    for r in json.loads((base / "fitted_metadata.json").read_text()):
        if r["model"] == "G_rfe10": select9[r["fit_end"]] = r["groups"][0]["selected_features"]
    overlap = [{"fit_end": c, "retained_types": len(set(select18[c]) & set(select9[c])),
                "jaccard": len(set(select18[c]) & set(select9[c])) / len(set(select18[c]) | set(select9[c]))} for c in sorted(select18)]
    pd.DataFrame(overlap).to_csv(assets / f"{PREFIX}_selection_overlap.csv", index=False)
    rows_md = "\n".join(f"| {labels[m]} | {aggregate.loc[m, 'rmse']:.3f} | {aggregate.loc[m, 'mae']:.3f} | {'--' if m == MEAN else str(wins[m]) + '/39'} |" for m in models)
    strata_labels = {"high_origin_volatility": "High origin volatility", "other_origin_volatility": "Other origin volatility",
                     "large_realized_move": "Large realized moves (ex post)", "other_realized_move": "Other realized moves"}
    stratum_rows = []
    for key, label in strata_labels.items():
        part = strata.loc[strata.stratum.eq(key)].set_index("model")
        stratum_rows.append((label, int(part.loc[MEAN, "observations"]), int(part.loc[MEAN, "currencies"]),
                             part.loc[GROUP, "rmse"] - part.loc[MEAN, "rmse"],
                             part.loc[BLEND, "rmse"] - part.loc[MEAN, "rmse"] if BLEND in part.index else np.nan))
    strata_md = "\n".join(f"| {label} | {n} / {cc} | {group:+.3f} | {blend:+.3f} |" for label, n, cc, group, blend in stratum_rows)
    old_interval = intervals.loc[intervals.model.eq(OLD) & intervals.reference.eq(MEAN)].set_index("block_months")
    blend_interval = intervals.loc[intervals.model.eq(BLEND) & intervals.reference.eq(MEAN)].set_index("block_months") if BLEND in aggregate.index else None
    passed = validation["passed"]
    report = f'''# Forecast checks: small average gains, few currencies improve

30 November 2026 | Three-month targets | 39 currencies | 4,172 matched observations

**Decision:** keep the currency training mean as the broad benchmark. The
18-month candidate's lower RMSE is concentrated in a few currencies. Reselecting
features and then blending with the mean do not establish a broad forecasting
improvement. The original nine-month specification remains unchanged.

## 1. Average error and breadth tell different stories

| Procedure | Mean currency RMSE | Mean currency MAE | Currencies beating mean on RMSE |
| --- | ---: | ---: | ---: |
{rows_md}

Lower error is better. The original 18-month result wins only **{wins[OLD]}/39**
currencies. Its median currency RMSE change is **{old_currency.rmse_delta.median():+.3f}**,
and median relative RMSE skill is **{old_currency.relative_rmse_skill_pct.median():+.2f}%**
(positive skill means improvement). Equal weighting of currency RMSEs still
allows a large absolute change in one volatile currency to dominate the average.

![Country-score concentration](assets/{breadth.name})

Argentina's own RMSE falls by
{abs(float(old_currency.loc[old_currency.currency.eq('ARS'), 'rmse_delta'].iloc[0])):.3f};
its contribution to the equal-currency average is
{float(old_currency.loc[old_currency.currency.eq('ARS'), 'rmse_delta'].iloc[0]) / 39:+.3f},
larger than the overall {deltas[OLD]:+.3f} gain. Omitting its score
changes the original result from {deltas[OLD]:+.3f} to **{omit[OLD]:+.3f}** versus
the mean. The reselected and blended candidates also turn worse without that
score ({omit[GROUP]:+.3f} and {omit[BLEND]:+.3f}). These are scoring sensitivities:
models were not retrained without Argentina, and no currency is removed from the
primary comparison.

## 2. Rerun the selector at 18 months, then take the next action

The earlier sensitivity retained feature lists chosen with nine-month inputs.
We reran the unchanged 43-to-10 recursive feature elimination procedure at all
four historical fit cutoffs using 18-month correlations and flags. Pooled and
grouped Ridge share the new dated lists, while each tunes its penalty using the
preceding tuning period. The grouped rerun scores **{aggregate.loc[GROUP, 'rmse']:.3f}**,
slightly worse than the original 18-month sensitivity. Feature-list Jaccard
overlap with the nine-month lists is {', '.join(f"{x['jaccard']:.2f}" for x in overlap)}
across the four cutoffs. No announcement field survives this selector; that is
a result for this selection criterion and coverage, not a claim that policy is irrelevant.

The rerun fails the predefined progression gate: MAE is worse, only
**{gate['currency_wins']}/39** currencies improve, and both paired uncertainty
intervals cross zero. It improves RMSE in {gate['fold_wins']}/3 periods.

The next action was therefore **shrink the grouped forecast toward the currency
training mean**, rather than add neural complexity. Joint tuning selected model
weights **{', '.join(f'{w:.2f}' for w in weights)}** across the three folds, from a
fixed five-weight grid. All weights and penalties use the preceding tuning
block only. The blend scores {aggregate.loc[BLEND, 'rmse']:.3f} RMSE but
{aggregate.loc[BLEND, 'mae']:.3f} MAE and wins {wins[BLEND]}/39 currencies; it still fails the same broad criteria.

![Period-specific errors](assets/{period_plot.name})

The latest period favors the mean on both RMSE and MAE for all three grouped
18-month candidates. These previously inspected periods are development
evidence; none is a newly untouched holdout.

## 3. Volatile origins and large realized moves

Differences below are candidate minus mean RMSE; negative is better. The same
rows are compared within each stratum. Strata have different currency coverage,
so their RMSEs do not decompose the full-sample mean by a simple weighted sum.

| Diagnostic stratum | Observations / currencies | Reselected grouped | Mean blend |
| --- | ---: | ---: | ---: |
{strata_md}

High volatility means origin-month volatility above that currency's training
80th percentile. Large moves exceed its training 90th percentile of absolute
targets; **this is an ex-post diagnostic, never a predictor**. Benefits for
large moves coexist with worse scores for ordinary moves. Blending helps some
losses while worsening the high-origin-volatility subset.

## 4. Other angles and uncertainty

- **Weighting:** pooled RMSE is {aggregate.loc[MEAN, 'pooled_rmse']:.3f} for the mean,
  {aggregate.loc[GROUP, 'pooled_rmse']:.3f} for the rerun and {aggregate.loc[BLEND, 'pooled_rmse']:.3f} for the blend.
  This emphasizes large squared errors; it does not imply broader currency skill.
- **Direction:** the mean gets {aggregate.loc[MEAN, 'equal_currency_directional_accuracy']:.1%} correct,
  versus {aggregate.loc[GROUP, 'equal_currency_directional_accuracy']:.1%} reselected and
  {aggregate.loc[BLEND, 'equal_currency_directional_accuracy']:.1%} blended. All three have
  {int(aggregate.loc[BLEND, 'direction_signals'])} nonzero scored signals here. No independent-row significance is claimed.
- **Bias and amplitude:** pooled actual-minus-prediction bias changes from
  {aggregate.loc[MEAN, 'mean_bias']:+.3f} for the mean to {aggregate.loc[BLEND, 'mean_bias']:+.3f} for the blend.
  Prediction SD divided by actual SD changes from {aggregate.loc[MEAN, 'prediction_sd_to_actual_sd']:.2f}
  to {aggregate.loc[BLEND, 'prediction_sd_to_actual_sd']:.2f}. These describe calibration, not a newly validated trading signal.
- **Dependence:** the original 18-month RMSE difference has conditional intervals
  [{old_interval.loc[6, 'conditional_block_low']:+.3f}, {old_interval.loc[6, 'conditional_block_high']:+.3f}]
  using six-month blocks and [{old_interval.loc[12, 'conditional_block_low']:+.3f}, {old_interval.loc[12, 'conditional_block_high']:+.3f}]
  using twelve-month blocks. The blend's intervals are
  [{blend_interval.loc[6, 'conditional_block_low']:+.3f}, {blend_interval.loc[6, 'conditional_block_high']:+.3f}] and
  [{blend_interval.loc[12, 'conditional_block_low']:+.3f}, {blend_interval.loc[12, 'conditional_block_high']:+.3f}].
  All cross zero. Blocks are synchronized across currencies/models within each
  fold and condition on fitted predictions; they do not correct all prior model searching.

The largest original improvements are {', '.join(old_best.currency)}; the largest
losses are {', '.join(old_worst.currency)}. Full per-currency results and all
leave-one-currency-out scoring checks are exported, not selected for a favorable headline.

## Decision and verification

The bounded sequence is complete: diagnose the apparent gain, rerun selection,
then test baseline anchoring. No further historical search or neural escalation
is justified by this run. A next research test needs a recorded specification
and genuinely new outcomes; the missing real-time vintages and incomplete policy
ledger remain material data limitations. The client's
[literature mapping](../data/client_literature_bridge.md) remains the methodological reference.

**{passed} relevant tests passed**; optional DTW was excluded. Inputs, fitted
implementation and outputs are hashed. The original currency-mean forecasts replay within 1e-10;
forecasts use identical untrimmed targets, mature training labels and dated
selectors. Review caught a subgroup-export filename collision. We corrected
the export and regenerated diagnostics from verified saved forecasts without
repeating fits; the exact original fitting source is archived in the result bundle.

[Frozen specification](../../config/forecast_diagnostics.json) |
[Reproduction](forecast_diagnostics_reproduction.md) |
[Independent review](forecast_diagnostics_review_2026-11-30.md) |
[All scores](../../reports/forecasting/forecast_diagnostics_2026-11-30/aggregate.csv)
'''
    md = ROOT / f"docs/reports/{PREFIX}.md"
    md.write_text(report)
    pdf = ROOT / "output/pdf/fx_forecast_diagnostics_2026-11-30.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(pdf), pagesize=(612, 792))
    c.setTitle("FX forecast diagnostics - 30 November 2026")
    c.setAuthor("FX research project")
    paragraph(c, "FORECAST CHECKS / 30 NOVEMBER 2026", 40, 754, 532, size=9, color=BLUE, bold=True)
    paragraph(c, "The gain is concentrated in a few currencies", 40, 729, 532, size=21, leading=25, bold=True)
    paragraph(c, f"Extending correlations from 9 to 18 months lowers average RMSE slightly, but most currencies do not improve. Reselecting the predictors and blending with the historical mean leave that conclusion unchanged. The forecasts still cover three months.",
              40, 688, 532, size=10.5, leading=14)
    paragraph(c, "39 currencies | 4,172 matched observations | Three-month forecasts", 40, 628, 532, size=9, color=GRAY)
    rows = [(labels[m], f"{aggregate.loc[m, 'rmse']:.3f}", f"{aggregate.loc[m, 'mae']:.3f}", "--" if m == MEAN else f"{wins[m]}/39") for m in models]
    table(c, 605, ["Procedure", "RMSE", "MAE", "Currency wins"], rows, [300, 70, 70, 92], row_height=24)
    paragraph(c, "Lower errors are better. Wins compare each currency's RMSE with its training mean.", 40, 448, 532, size=8, color=GRAY)
    c.drawImage(ImageReader(str(breadth)), 40, 245, width=532, height=173, mask="auto")
    paragraph(c, "The apparent advantage reverses when Argentina's score is omitted.", 40, 229, 532, size=12, bold=True)
    paragraph(c, f"For the original 18-month candidate, all-currency RMSE changes by {deltas[OLD]:+.3f}; without Argentina's score it changes by {omit[OLD]:+.3f}. Its median currency change is {old_currency.rmse_delta.median():+.3f}. The models were not retrained without Argentina, and all 39 currencies remain in the primary scores.",
              40, 204, 532, size=10, leading=14)
    paragraph(c, "The nine-month primary experiment remains unchanged. These 18-month comparisons are an exploratory follow-up using the same revised-data snapshot and previously inspected periods.",
              40, 125, 532, size=9, leading=12, color=GRAY)
    footer(c, 1); c.showPage()
    paragraph(c, "RERUNS / WHAT CHANGED", 40, 754, 532, size=9, color=BLUE, bold=True)
    paragraph(c, "The reruns still lack broad support", 40, 729, 532, size=20, leading=24, bold=True)
    paragraph(c, f"Round 1 rebuilt all 43-to-10 selections at four dated cutoffs with 18-month inputs. Round 2 tuned a blend with the mean on preceding tuning periods only. Learned-model weights were {', '.join(f'{w:.2f}' for w in weights)}. Each round still wins only {wins[GROUP]}/39 currencies and has worse aggregate MAE than the mean.",
              40, 668, 532, size=10, leading=13.5)
    c.drawImage(ImageReader(str(period_plot)), 40, 440, width=532, height=166, mask="auto")
    paragraph(c, "Where do the models help?", 40, 425, 532, size=12, bold=True)
    rows = [(label.replace(" (ex post)", "*"), f"{n} / {cc}", f"{group:+.3f}", f"{blend:+.3f}") for label, n, cc, group, blend in stratum_rows]
    table(c, 401, ["Subset", "Rows / currencies", "Reselected", "Blend"], rows, [242, 118, 86, 86], row_height=22)
    paragraph(c, "Differences versus mean RMSE; negative is better. Volatility thresholds use training data. *Large realized moves are ex-post diagnostics, not predictors. Subset coverage differs.",
              40, 280, 532, size=8, leading=11, color=GRAY)
    paragraph(c, "Decision: keep the simple mean as the broad benchmark.", 40, 235, 532, size=12, bold=True)
    paragraph(c, f"The reselected model improves only {gate['currency_wins']} currencies. Six- and twelve-month paired-block intervals cross zero, and the blend also fails the broad criteria. The blend's directional accuracy is {aggregate.loc[BLEND, 'equal_currency_directional_accuracy']:.1%} versus {aggregate.loc[MEAN, 'equal_currency_directional_accuracy']:.1%} for the mean ({int(aggregate.loc[BLEND, 'direction_signals'])} nonzero signals each), without a significance claim. Stop this bounded historical search; test a recorded challenger on genuinely new outcomes before a neural-model step.",
              40, 210, 532, size=10, leading=13)
    paragraph(c, f"Checks: {passed} relevant tests passed; optional DTW excluded. Training labels mature before fitting; selections, thresholds and tuning are dated; original targets remain untrimmed. Revised vintages and incomplete policy coverage remain. Source: frozen configs, matched forecasts and independent code review in the repository. The detailed Markdown analysis contains all angles, intervals and reproduction commands.",
              40, 112, 532, size=8, leading=10.5, color=GRAY)
    footer(c, 2); c.save()
    reader = pdfium.PdfDocument(str(pdf))
    assert len(reader) == 2
    rendered = ROOT / "tmp/pdfs/forecast_diagnostics_2026-11-30"
    rendered.mkdir(parents=True, exist_ok=True)
    text_pages = []
    for number in range(len(reader)):
        page = reader[number]
        text_page = page.get_textpage()
        text_pages.append(text_page.get_text_range())
        page.render(scale=1.6).to_pil().save(rendered / f"page-{number + 1}.png")
        text_page.close(); page.close()
    reader.close()
    text = "\n".join(text_pages)
    for token in ["4.699", "4.695", "12/39", "39 currencies"]:
        assert token in text, token
    evidence = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "result_manifest_sha256": sha256(bundle / "manifest.json"),
                "validation_sha256": sha256(validation_path), "report_sha256": sha256(md), "pdf_sha256": sha256(pdf),
                "figures": {str(p.relative_to(ROOT)): sha256(p) for p in [breadth, period_plot]},
                "builder_sha256": sha256(Path(__file__).resolve()), "pdf_pages": 2,
                "rendering_engine": "PDFium (pypdfium2); Poppler unavailable",
                "round1_gate": gate, "round2_gate_assessment": blend_gate, "focused_tests_passed": passed}
    (assets / f"{PREFIX}_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Saved detailed Markdown, two figures and verified two-page PDF.", flush=True)


if __name__ == "__main__":
    main()
