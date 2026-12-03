"""Build a results brief and technical appendix from the frozen neural FX study."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "neural_project_2026-12-01"
BUNDLE = ROOT / "reports/forecasting" / PREFIX
ASSETS = ROOT / "docs/reports/assets"
MD = ASSETS.parent / f"{PREFIX}.md"
PDF = ROOT / "output/pdf" / f"fx_{PREFIX}.pdf"
RENDERED = ROOT / "tmp/pdfs" / PREFIX
VALIDATION = ASSETS / "neural_project_validation_2026-12-01.json"
MODELS = {
    "random_walk": "Random walk",
    "ar1": "Direct AR",
    "taylor": "Taylor proxy",
    "elastic_net": "Elastic net",
    "currency_mean": "Currency mean",
    "nn_shared": "Shared neural net",
    "nn_embedding": "Embedding neural net",
    "nn_individual": "Individual neural nets",
}
NEURAL = tuple(k for k in MODELS if k.startswith("nn_"))
LEARNED = ("elastic_net", *NEURAL)
HORIZONS = (1, 3, 12)
CASES = tuple((h, credit) for h in HORIZONS for credit in (False, True))
GROUPS = {"all": "All currencies", "advanced": "Advanced economies",
          "emerging_and_developing": "Emerging and developing economies"}
RATIO = "mean_currency_rmse_ratio_vs_rw"
WINS = "n_currencies_beating_rw"
INK, BLUE, TEAL, ORANGE, GRAY, PALE = "#193747", "#245B91", "#087F7A", "#A94B22", "#4C616F", "#EBF3F5"
MARGIN = 47
WIDTH = 518
FLOOR = 55
NUM_PAGES = 16
RESULT_PAGES = 6
SMART_CARRY_PAPER = "https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf"
PREDICTION_REDUX_PAPER = "https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf"
TAYLOR_PAPER = "https://www.nber.org/system/files/working_papers/w18330/w18330.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": GRAY, "ytick.color": INK, "text.color": INK,
})


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def amount(value, places=3, signed=False):
    return f"{value:{'+' if signed else ''}.{places}f}" if pd.notna(value) else "n/a"


def count(value):
    return f"{int(value):,}"


def credit_name(credit):
    return "On" if credit else "Off"


def ratio_relation(value):
    return "below" if value < 1 else "above" if value > 1 else "equal to"


def case_label(horizon, credit):
    return f"{horizon}m {credit_name(credit).lower()}"


def interval_text(row, places=3):
    return f"{amount(row.point_difference, places, signed=True)} [{amount(row.low, places, signed=True)}, {amount(row.high, places, signed=True)}]"


def interval_status(low, high):
    return "lies below zero" if high < 0 else "lies above zero" if low > 0 else "spans zero"


def save_figure(fig, name):
    path = ASSETS / f"{PREFIX}_{name}.png"
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)
    return path


def ratio_figure(scores, group):
    matrix = np.array([[scores.loc[(group, h, credit, m), RATIO] for h, credit in CASES] for m in MODELS])
    fig, ax = plt.subplots(figsize=(7.3, 4.12))
    bound = max(.02, float(np.abs(matrix - 1).max()))
    norm = TwoSlopeNorm(vmin=1-bound, vcenter=1, vmax=1+bound)
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", norm=norm)
    ax.set_yticks(range(len(MODELS)), list(MODELS.values()))
    ax.set_xticks(range(len(CASES)), [f"{h}m\n{credit_name(c)}" for h, c in CASES])
    ax.tick_params(length=0, pad=7)
    for row, column in np.ndindex(matrix.shape):
        value = matrix[row, column]
        ax.text(column, row, f"{value:.3f}", ha="center", va="center",
                color="white" if abs(value-1) > .66*bound else INK, fontsize=10)
    ax.axvline(1.5, color="white", lw=3)
    ax.axvline(3.5, color="white", lw=3)
    ax.axhline(4.5, color="white", lw=3)
    ax.set_xlabel("Horizon and USD credit setting", labelpad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=.032, pad=.036)
    cbar.set_ticks([1-bound, 1, 1+bound], labels=[f"{1-bound:.2f}", "1.00", f"{1+bound:.2f}"])
    fig.subplots_adjust(left=.30, right=.91, bottom=.21, top=.98)
    return save_figure(fig, f"ratios_{group}")


def coverage_figure(coverage):
    fig, ax = plt.subplots(figsize=(7.3, 3.33))
    for h, color in zip(HORIZONS, (BLUE, TEAL, ORANGE)):
        sub = coverage.loc[coverage.horizon.eq(h)]
        date = pd.PeriodIndex(sub.origin, freq="M").to_timestamp()
        ax.plot(date, sub.matched_eligible, color=color, label=f"{h}-month", lw=1.9,
                linestyle={1: "-", 3: "--", 12: ":"}[h])
    ax.set_ylabel("Scored currencies per origin")
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(loc="lower right", frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    return save_figure(fig, "coverage")


def process_figure(name, items):
    fig, ax = plt.subplots(figsize=(7.3, 2.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    slots = np.linspace(.16, .84, len(items))
    for i, (title, detail) in enumerate(items):
        x = slots[i]
        block = FancyBboxPatch((x-.149, .20), .298, .65, boxstyle="round,pad=.008,rounding_size=.025",
                               facecolor=PALE, edgecolor="#BAD1D7", lw=1)
        ax.add_patch(block)
        ax.text(x, .72, title, ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(x, .46, detail, ha="center", va="center", fontsize=10, linespacing=1.55)
        if i < len(items)-1:
            ax.annotate("", xy=(slots[i+1]-.161, .52), xytext=(x+.161, .52),
                        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.5})
    fig.subplots_adjust(left=.005, right=.995, top=.99, bottom=.01)
    return save_figure(fig, name)


def architecture_figure():
    fig, ax = plt.subplots(figsize=(7.3, 3.15))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    headings = [("Architecture", .015), ("Information", .30), ("Hidden layer", .55), ("Forecast", .83)]
    for label, x in headings:
        ax.text(x, .91, label, weight="bold", fontsize=11)
    rows = [
        ("Shared", "Same inputs", "One shared MLP", "One return"),
        ("Embedding", "Inputs + 2 learned\ncurrency values", "One shared MLP", "One return"),
        ("Individual", "Same inputs routed\nby currency", "Separate MLPs", "One return"),
    ]
    for y, row, color in zip((.72, .46, .20), rows, (BLUE, TEAL, ORANGE)):
        ax.hlines(y-.12, 0, 1, color="#D7E3E7", lw=1)
        ax.text(.015, y, row[0], color=color, weight="bold", va="center")
        for x, label in zip((.30, .55, .83), row[1:]):
            ax.text(x, y, label, va="center", fontsize=10)
        for x in (.255, .505, .765):
            ax.annotate("", xy=(x+.026, y), xytext=(x, y),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.15})
    fig.subplots_adjust(left=.01, right=.997, top=.985, bottom=.005)
    return save_figure(fig, "architectures")


def calibration_figure(calibration):
    representative = calibration[(3, True)]
    fig, ax = plt.subplots(figsize=(7.3, 3.0))
    for model, color in zip(NEURAL, (BLUE, TEAL, ORANGE)):
        record = next(r for r in representative["records"] if r["model"] == model and r["seed"] == 0)
        history = pd.DataFrame(record["history"])
        epoch = record["best_epoch"]
        ax.plot(history.epoch, history.validation_mse, color=color, label=MODELS[model], linewidth=1.8)
        best = history.loc[history.epoch.eq(epoch), "validation_mse"].iloc[0]
        ax.scatter(epoch, best, color=color, s=30, zorder=3)
    ax.set_xlabel("Pre-2010 training epoch")
    ax.set_ylabel("Validation MSE (standardized target)")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return save_figure(fig, "calibration")


def credit_figure(credit):
    fig, axes = plt.subplots(ncols=3, figsize=(7.3, 3.0), sharey=True, sharex=True)
    for ax, h in zip(axes, HORIZONS):
        sub = credit.loc[credit.group.eq("all") & credit.horizon.eq(h)].set_index("model").loc[list(LEARNED)]
        for position, ((_, row), color) in enumerate(zip(sub.iterrows(), (GRAY, BLUE, TEAL, ORANGE))):
            ax.hlines(position, row.low, row.high, color=color, lw=1.5)
            ax.scatter(row.point_difference, position, color=color, s=27, zorder=3)
        ax.axvline(0, lw=.9, color=GRAY, ls="--")
        ax.set_title("1 month" if h == 1 else f"{h} months", fontsize=11, pad=8)
        ax.grid(axis="x", alpha=.13)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0].set_yticks(range(len(LEARNED)), [MODELS[m] for m in LEARNED], fontsize=9)
    axes[0].invert_yaxis()
    fig.supxlabel("Change in the mean currency RMSE ratio, credit on minus off", fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, 1))
    return save_figure(fig, "credit_effect")


def ratio_distribution(currency):
    sub = currency.loc[currency.seed.eq(-1) & currency.credit & currency.horizon.eq(3)]
    fig, axes = plt.subplots(ncols=2, figsize=(7.3, 3.28), sharex=True, sharey=True)
    for ax, group in zip(axes, list(GROUPS)[1:]):
        g = sub.loc[sub.group.eq(group)]
        ax.axvline(1, lw=.9, color=GRAY, ls="--")
        for i, (model, color) in enumerate(zip(LEARNED, (GRAY, BLUE, TEAL, ORANGE))):
            values = g.loc[g.model.eq(model), "rmse_ratio_vs_rw"].dropna().sort_values().to_numpy()
            offsets = np.linspace(-.12, .12, len(values))
            ax.scatter(values, i+offsets, color=color, s=12, alpha=.67)
            ax.scatter(np.median(values), i, s=46, marker="D", color="white", edgecolors=color, zorder=3)
        ax.set_title("Advanced" if group == "advanced" else "Emerging and developing", fontsize=11)
        ax.grid(axis="x", alpha=.16)
    axes[0].set_yticks(range(len(LEARNED)), [MODELS[m] for m in LEARNED], fontsize=9)
    axes[0].invert_yaxis()
    fig.supxlabel("Currency RMSE divided by its random-walk RMSE", fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, 1))
    return save_figure(fig, "currency_breadth")


def annual_figure(annual):
    sub = annual.loc[annual.seed.eq(-1) & annual.credit & annual.group.eq("all")]
    fig, axes = plt.subplots(nrows=3, figsize=(7.3, 4.25), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        ax.axhline(1, color=GRAY, ls="--", lw=.9)
        for model, color in zip(LEARNED, (GRAY, BLUE, TEAL, ORANGE)):
            selected = sub.loc[sub.model.eq(model) & sub.horizon.eq(h)].sort_values("year")
            ax.plot(selected.year, selected[RATIO], color=color, label=MODELS[model], linewidth=1.3)
        ax.text(.015, .93, f"{h}m", transform=ax.transAxes, fontsize=10, va="top",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1.5})
        ax.grid(axis="y", alpha=.14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, ncol=2, fontsize=9)
    fig.supxlabel("Forecast origin year (partial final year for each horizon)", fontsize=10)
    fig.supylabel("Mean currency RMSE ratio", fontsize=10)
    fig.tight_layout(rect=(.035, .06, 1, .89), h_pad=1)
    return save_figure(fig, "annual")


def add_link(label, url):
    return f"[{label}]({url})"


def canvas_text(value):
    text = escape(str(value)).replace("–", "-").replace("—", "-").replace("−", "-")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\[([^]]+)\]\(([^)]+)\)",
                  r'<a href="\2" color="#245B91"><u>\1</u></a>', text)


def draw_paragraph(c, text, x, top, width, size, leading, color=INK, bold=False):
    p = Paragraph(canvas_text(text), ParagraphStyle(
        "text", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
        leading=leading, textColor=colors.HexColor(color), splitLongWords=False,
    ))
    _, height = p.wrap(width, 1000)
    if top-height < FLOOR:
        raise ValueError(f"PDF overflow at {top-height:.0f}: {text[:88]}")
    p.drawOn(c, x, top-height)
    return top-height


def draw_table(c, top, header, rows, widths):
    def cell(value, bold):
        return Paragraph(canvas_text(value), ParagraphStyle(
            "cell", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=9.1,
            leading=11.5, textColor=colors.HexColor(INK),
        ))

    table = Table([[cell(v, True) for v in header]] + [[cell(v, False) for v in r] for r in rows],
                  colWidths=[WIDTH*w/sum(widths) for w in widths])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALE)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFB")]),
        ("LINEBELOW", (0, 0), (-1, 0), .7, colors.HexColor("#BFD5DB")),
        ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor("#C9D8DE")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    _, height = table.wrap(WIDTH, 1000)
    if top-height < FLOOR:
        raise ValueError(f"Table overflow for {header} at {top-height:.0f}")
    table.drawOn(c, MARGIN, top-height)
    return top-height


def para(text):
    return "paragraph", text


def subhead(text):
    return "subhead", text


def callout(text):
    return "callout", text


def table(header, rows, widths):
    return "table", (header, list(rows), widths)


def figure(path, caption, height):
    return "figure", (path, caption, height)


def write_report(pages):
    if len(pages) != NUM_PAGES:
        raise ValueError("Unexpected number of report pages")
    PDF.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(PDF), pagesize=letter)
    c.setTitle("Neural exchange-rate forecasts | Results and technical appendix")
    c.setSubject("Monthly forecasts across 39 currencies at 1, 3 and 12 months")
    md = ["# Neural exchange-rate forecasts", "",
          "1 December 2026 · 39 currencies · 1-, 3- and 12-month horizons", ""]
    for number, (section, title, deck, blocks) in enumerate(pages, 1):
        in_results = number <= RESULT_PAGES
        section_label = section if in_results else f"Technical appendix / {section}"
        c.setFillColor(colors.HexColor(TEAL if in_results else GRAY))
        c.rect(MARGIN, 745, 24, 3, fill=True, stroke=False)
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(MARGIN+32, 743, section_label.upper())
        top = draw_paragraph(c, title, MARGIN, 724, WIDTH, 27 if number == 1 else 24, 31, bold=True)
        top = draw_paragraph(c, deck, MARGIN, top-10, WIDTH, 12.2, 17, color=GRAY)-18
        if number == RESULT_PAGES + 1:
            md.extend(["---", "", "# Technical appendix", ""])
        md.extend([f"## {number}. {title}", "", f"_{deck}_", ""])
        for kind, content in blocks:
            if kind == "paragraph":
                top = draw_paragraph(c, content, MARGIN, top, WIDTH, 11, 15)-11
                md.extend([content, ""])
            elif kind == "subhead":
                top = draw_paragraph(c, content, MARGIN, top-4, WIDTH, 12.5, 15.5, bold=True)-8
                md.extend([f"### {content}", ""])
            elif kind == "callout":
                start = top
                top = draw_paragraph(c, content, MARGIN+13, top-9, WIDTH-20, 11.2, 15.8, color=BLUE)
                c.setStrokeColor(colors.HexColor(TEAL))
                c.setLineWidth(2)
                c.line(MARGIN+1, start-5, MARGIN+1, top-4)
                top -= 16
                md.extend([f"> {content}", ""])
            elif kind == "metric_strip":
                top = draw_metric_strip(c, top, content)
                md.extend([f"- **{value}** {label}" for value, label, _ in content])
                md.append("")
            elif kind == "table":
                header, rows, widths = content
                top = draw_table(c, top, header, rows, widths)-12
                md.extend(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"]*len(header)) + " |"])
                md.extend("| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |" for r in rows)
                md.append("")
            elif kind == "figure":
                path, caption, height = content
                img = ImageReader(str(path))
                w, h = img.getSize()
                display_width = min(WIDTH, height*w/h)
                display_height = display_width*h/w
                if top-display_height < FLOOR:
                    raise ValueError(f"Figure overflow on page {number}: {path}")
                c.drawImage(img, MARGIN+(WIDTH-display_width)/2, top-display_height, display_width, display_height)
                top = draw_paragraph(c, caption, MARGIN, top-display_height-6, WIDTH, 9.3, 12.3, color=GRAY)-13
                md.extend([f"![{caption}](assets/{path.name})", "", caption, ""])
        c.setStrokeColor(colors.HexColor("#CBD8DE"))
        c.setLineWidth(.6)
        c.line(MARGIN, 37, MARGIN+WIDTH, 37)
        c.setFillColor(colors.HexColor(GRAY))
        c.setFont("Helvetica", 8.3)
        c.drawString(MARGIN, 23, "FX forecasting research  /  1 December 2026")
        section_page = number if in_results else number-RESULT_PAGES
        section_length = RESULT_PAGES if in_results else NUM_PAGES-RESULT_PAGES
        section_name = "Results" if in_results else "Appendix"
        c.drawRightString(MARGIN+WIDTH, 23,
                          f"{section_name} {section_page}/{section_length}   ·   {number:02d} / {NUM_PAGES}")
        c.showPage()
    c.save()
    MD.write_text("\n".join(md) + "\n")


def winner(scores, group, horizon, credit, models):
    case = scores.loc[(group, horizon, credit), :].loc[list(models)]
    model = case[RATIO].idxmin()
    return model, case.loc[model]


def result_page(scores, group, intervals):
    title = {"all": "Forecast errors across all currencies", "advanced": "Results for advanced economies",
             "emerging_and_developing": "Results for emerging and developing economies"}[group]
    rows = []
    for h, credit in CASES:
        best, b = winner(scores, group, h, credit, MODELS)
        neural, n = winner(scores, group, h, credit, NEURAL)
        rows.append((f"{h}m / {credit_name(credit).lower()}", MODELS[best], amount(b[RATIO]),
                     MODELS[neural], amount(n[RATIO]), f"{int(n[WINS])}/{int(n.n_currencies)}"))
    _, ref = winner(scores, group, 3, True, ("random_walk",))
    neural, primary = winner(scores, group, 3, True, NEURAL)
    best, best_row = winner(scores, group, 3, True, MODELS)
    deck = f"Equal-currency error comparisons on a common set of {count(ref.n)} three-month forecasts."
    if group == "all":
        extra = (f"At three months with credit, the leading neural net has mean currency RMSE "
                 f"{primary.mean_currency_rmse:.3f} and MAE {primary.mean_currency_mae:.3f}, in log percentage points. "
                 f"Random-walk values are {ref.mean_currency_rmse:.3f} and {ref.mean_currency_mae:.3f}. "
                 f"Its pooled RMSE ratio is {primary.rmse_ratio_vs_rw:.3f}, which gives more influence to larger errors in log points. Page 13 examines breadth.")
    else:
        extra = (f"The leading three-month neural net has median currency R² "
                 f"{primary.median_currency_r2_vs_rw_pct:+.2f}% and mean currency R² "
                 f"{primary.mean_currency_r2_vs_rw_pct:+.2f}% with credit. It has MAE "
                 f"{primary.mean_currency_mae:.3f} versus the random walk's {ref.mean_currency_mae:.3f}. "
                 "These subgroup scores evaluate forecasts from the same fits that generated the full-panel results.")
    if group == "emerging_and_developing":
        linear = intervals.loc[intervals.model.eq("elastic_net") & intervals.reference.eq("random_walk")
                               & intervals.group.eq(group) & intervals.horizon.eq(3) & intervals.credit].iloc[0]
        extra = (f"The elastic-net improvement over the random walk is small. Its paired ratio difference "
                 f"is {interval_text(linear, 4)}. The leading neural net's median currency R² is "
                 f"{primary.median_currency_r2_vs_rw_pct:+.2f}%.")
    return "Results", title, deck, [
        figure(ratio_figure(scores, group),
               "Each column uses the same currency-months for all models. Blue is below 1.00, the random-walk reference. Red is above it.",
               252),
        table(["Horizon / credit", "Lowest error", "Ratio", "Best neural net", "Ratio", "Currencies won"],
              rows, [1.1, 1.6, .53, 1.75, .53, .82]),
        para(f"At three months with credit, **{MODELS[best]}** leads at **{best_row[RATIO]:.3f}**. "
             f"{MODELS[neural]} has the lowest neural ratio at {primary[RATIO]:.3f}, with "
             f"{int(primary[WINS])}/{int(primary.n_currencies)} currencies beating the random walk."),
        para(extra),
    ]


def method_pages(scores, coverage, prepared, calibration, inputs):
    lead, lead_row = winner(scores, "all", 3, True, NEURAL)
    overall, overall_row = winner(scores, "all", 3, True, MODELS)
    general_wins = sum(winner(scores, "all", h, credit, MODELS)[0] == "random_walk" for h, credit in CASES)
    neural_scores = [scores.loc[(group, h, c, m), RATIO]
                     for group in GROUPS for h, c in CASES for m in NEURAL]
    neural_win_count = sum(r < 1 for r in neural_scores)
    first_rows = []
    case_rows = []
    for h in HORIZONS:
        c = coverage.loc[coverage.horizon.eq(h)]
        first, last = c.iloc[0], c.iloc[-1]
        first_rows.append(("1 month" if h == 1 else f"{h} months", first.origin, last.origin, count(first.raw_eligible),
                           count(first.matched_eligible), count(c.matched_eligible.sum()),
                           count(c.excluded_insufficient_history.sum())))
        for credit in (False, True):
            model, row = winner(scores, "all", h, credit, NEURAL)
            best, result = winner(scores, "all", h, credit, MODELS)
            case_rows.append((case_label(h, credit), MODELS[model], amount(row[RATIO]),
                              f"{int(row[WINS])}/{int(row.n_currencies)}", MODELS[best], amount(result[RATIO])))
    advanced = ", ".join(k for k in prepared["currencies"] if prepared["groups"][k] == "advanced")
    emde = ", ".join(k for k in prepared["currencies"] if prepared["groups"][k] == "emerging_and_developing")
    credit_start = inputs.index.get_level_values("period")[inputs.eligible_input].min()
    opt_portion = {column: inputs.loc[inputs.eligible_input, column].isna().mean()
                   for column in ("rate_diff", "inflation_diff")}
    cal_rows = [(case_label(h, c), n["training_currencies"], count(n["training_rows"]), count(n["validation_rows"]),
                 n["epochs"]["shared"], n["epochs"]["embedding"], n["epochs"]["individual"],
                 f'{n["elastic_net"]["alpha"]:g} / {n["elastic_net"]["l1_ratio"]:g}')
                for (h, c), n in calibration.items()]
    docs = "https://data.bis.org/topics/"
    credit_source = add_link("BIS Global Liquidity Indicators", docs+"GLI")
    eer_source = add_link("BIS effective exchange rates", docs+"EER")
    return [
        ("Executive summary", "Can compact neural networks forecast exchange rates?",
         "39 currencies · 1-, 3- and 12-month horizons · Monthly historical evaluation from January 2010", [
             callout(f"At three months with credit, **{MODELS[overall]}** has the lowest aggregate error ratio "
                     f"at **{overall_row[RATIO]:.3f}**. {MODELS[lead]} leads the neural models at "
                     f"**{lead_row[RATIO]:.3f}**, {ratio_relation(lead_row[RATIO])} the random-walk reference of 1.000, "
                     f"with lower errors in **{int(lead_row[WINS])}/39 currencies**."),
             para(f"The random walk ranks first in **{general_wins} of 6** full-panel comparisons. "
                  f"Neural models beat it in **{neural_win_count} of {len(neural_scores)}** model, horizon, "
                  "credit and reporting-group combinations. Each neural score uses the average of three seed forecasts. "
                  "The table gives historical point estimates."),
             table(["Horizon / credit", "Lowest-error neural net", "Ratio", "Wins", "Lowest error overall", "Ratio"],
                   case_rows, [1, 1.65, .55, .55, 1.60, .55]),
             subhead("How to read the comparison"),
             para("A ratio of 0.97 means the currency's root mean square forecast error is 3% lower than the "
                  "random walk's. A ratio of 1.03 means it is 3% higher. The aggregate averages these ratios "
                  "equally across currencies, so a volatile currency's large error measured in log points "
                  "has limited influence on the result."),
             para("The forecasting task is an end-of-month prediction of the cumulative change in the local "
                  "currency price of a US dollar. Page 12 isolates USD credit on matched rows. Pages 13-17 "
                  "test breadth, stability and the sensitivity of the comparisons."),
         ]),
        ("Study design", "What the experiment tests",
         "One forecasting task, six matched comparisons and three ways to share information across currencies.", [
             subhead("The forecasting problem"),
             para("The target is 100 × log(S[t+h] / S[t]), where S is local currency units per US dollar and h "
                  "is 1, 3 or 12 months. A positive return is local-currency depreciation. The random walk "
                  "forecasts zero change, which leaves the expected future exchange-rate level at the origin level."),
             subhead("The three questions"),
             table(["Question", "Comparison", "Evidence"], [
                 ("Does a nonlinear model improve error?", "Three neural architectures against four required benchmarks and a historical mean.",
                  "Equal-currency RMSE ratio, level errors and country wins."),
                 ("Is there value in sharing information?", "One pooled fit, one pooled fit with currency embeddings, and separate fits.",
                  "Matched model scores, subgroup results and seed ranges."),
                 ("Does USD credit add forecasting information?", "Re-estimate each learned specification with both credit columns present or removed.",
                  "Same-row ratio changes and paired calendar-block intervals."),
             ], [1.15, 2.1, 1.65]),
             subhead("How the starting papers inform the design"),
             para("The use of regularized FX predictors draws on Filippou, Rapach, Taylor and Zhou (2021). "
                  "The no-change benchmark and comparisons across horizons, currencies and metrics follow the "
                  "evaluation approach of Cheung, Chinn, Garcia Pascual and Zhang (2019). The three neural nets "
                  "adapt these ideas to this project's monthly panel and original predictors. "
                  + add_link("2021 working paper", SMART_CARRY_PAPER) + " · "
                  + add_link("2019 author copy", PREDICTION_REDUX_PAPER) + "."),
             subhead("What changed from earlier experiments"),
             para("The requested neural exercise proceeds as a separate core comparison after the earlier clustering progression "
                  "review. The model input set returns to the original economic variables. Rolling correlations, regime flags, "
                  "announcement variables, feature selection and cluster membership are outside this design. "
                  "Country classifications enter only when reporting subgroup scores."),
             para("A common history rule requires 36 mature eligible observations before a currency can be forecast. "
                  "The credit-disabled models use the observed-credit domain too, so the credit comparison measures a "
                  "feature change holding currency-month coverage fixed. Earlier results use different windows or features."),
         ]),
        ("Sample", "Which currencies and months enter",
         "The roster and monthly scoring support capture two different aspects of coverage.", [
             para(f"The BIS source panel spans {prepared['sample']['monthly_window']['start']} through {prepared['source_end']}. "
                  "The roster contains 16 advanced and 23 emerging and developing (EMDE) currencies, using pinned "
                  "April 2026 IMF economy groups. The euro area has a single EUR series."),
             figure(coverage_figure(coverage),
                    "Lines show matched currency coverage at each forecast origin. The 12-month series ends earlier because its outcomes take longer to mature.", 207),
             table(["Horizon", "First", "Last", "First input-eligible", "First scored", "Total rows", "History exclusions"],
                   first_rows, [1, .75, .75, 1.15, 1, .82, 1.23]),
             para("USD pegs AED, HKD and SAR are excluded throughout. FX history is reset across currency launch, "
                  "missing FX and excluded months. The pinned USD-peg windows for ARS end January 2002, for MYR "
                  "end July 2005, and for CNY end July 2006 and June 2010. A target must stay within a contiguous retained FX segment."),
             para(f"**Advanced (16)** {advanced}."),
             para(f"**EMDE (23)** {emde}."),
         ]),
        ("Inputs", "The original signals and their timing",
         "Seven local predictors, three common predictors and four indicators for data availability.", [
             table(["Economic input", "Construction", "Most recent reference"], [
                 ("FX momentum (3)", "Cumulative log changes over the trailing 1, 3 and 12 months.", "Origin month"),
                 ("FX volatility (1)", "Annualized sample standard deviation of the last 12 monthly log changes.", "Origin month"),
                 ("REER gap (1)", "Real effective exchange rate in logs vs the preceding 60-month log mean, scaled by 100.", "Two months earlier"),
                 ("Rate and inflation (2)", "Domestic-minus-US policy rates and domestic-minus-US YoY log CPI inflation.", "One and two months earlier, respectively"),
                 ("Broad USD index (1)", "Monthly log change in the BIS broad US nominal effective exchange rate.", "One month earlier"),
                 ("USD credit (2)", "Log of the USD credit stock and its 4-quarter log change × 100.", "Two quarters earlier"),
             ], [1.08, 2.20, 1.03]),
             figure(process_figure("credit_timeline", [
                 ("Q1 credit history", "USD credit stock\nplus prior-year base"),
                 ("Two-quarter lag", "Look up the exact Q1\nstock and annual change"),
                 ("Q3 forecast origins", "July, August and\nSeptember share inputs"),
             ]), "Illustrative calendar mapping. Each forecast uses the two-quarter lag of its origin quarter.", 125),
             para(f"On input-eligible rows starting {credit_start}, the policy rate differential is missing on "
                  f"{opt_portion['rate_diff']:.1%} and the inflation differential on {opt_portion['inflation_diff']:.1%}. "
                  "Each dated fit uses its own pooled training median to fill blanks. Each differential also has "
                  "a missing-value indicator and a separate flag for a permitted one-month causal carry."),
             para("The USD index measures the BIS trade-weighted broad basket. Credit is an aggregate common input "
                  "from BIS series Q:USD:3P:N:A:I:B:USD. The project calculates annual credit growth from the "
                  "stock series. " + eer_source + " · " + credit_source + "."),
         ]),
        ("Chronology", "Only finished outcomes enter training",
         "The simulated timeline prevents a model from seeing the return it is being asked to predict.", [
             figure(process_figure("target_timeline", [
                 ("Past training row", "October 2019 origin\nends January 2020"),
                 ("Fit and forecast", "January 2020 origin\nuses matured outcomes"),
                 ("Score after the fact", "April 2020 outcome\nresolves the forecast"),
             ]), "Illustration for the three-month horizon. Training endpoints can equal the current origin.", 156),
             subhead("At each monthly origin"),
             para("Start with only observations whose future outcomes end by that month. Count mature rows "
                  "per currency, then retain currencies meeting the 36-row requirement. Fit imputation, "
                  "predictor scaling and target scaling on the resulting expanding historical window. "
                  "Refit all coefficients and neural weights on this window and predict the next h months."),
             subhead("Before the January 2010 evaluation"),
             para("Calibration starts with training targets ending by December 2007. Validation origins start "
                  "January 2008 and their outcomes end no later than December 2009. Validation data select the "
                  "elastic-net penalty and neural epoch counts. Those choices remain fixed through the evaluation."),
             subhead("Why the matched rows matter"),
             para("The final score uses the same realized return wherever a model comparison appears. "
                  "Each credit pair also uses equal training support. At twelve months, a January 2020 "
                  "forecast can use a January 2019 training origin if its outcome ends January 2020. "
                  "A February 2019 training origin still has one month left to mature."),
             callout("These are pseudo-out-of-sample forecasts built from revised historical inputs and conservative "
                     "reference lags. A real-time reconstruction would need the releases actually available at each origin."),
         ]),
        ("Benchmarks", "Four required models and a mean control",
         "The linear and no-change benchmarks establish what the neural models have to improve on.", [
             table(["Benchmark", "Dated fit and forecast", "What the comparison measures"], [
                 ("Random walk", "No fitted coefficients. Forecast zero cumulative log change at every horizon.", "Does a forecast improve on keeping today's level?"),
                 ("Direct AR", "Currency-level OLS: intercept plus preceding h-month FX change. Fit separately for each h.", "Does persistence or reversal in a matching-horizon movement predict the next move?"),
                 ("Taylor proxy", "Currency-level OLS: intercept, policy and inflation differentials and REER gap.", "How far can a small local macro regression go?"),
                 ("Elastic net", "One pooled penalized linear fit on the same transformed inputs as the shared net.", "Does the hidden layer help beyond a regularized common linear specification?"),
                 ("Currency mean", "Mean of the currency's mature training returns at that horizon.", "Does any model improve on historical average drift?"),
             ], [1.08, 2.1, 1.85]),
             subhead("Each horizon is a separate prediction"),
             para("At three months, the direct AR uses the past three-month movement to forecast the next "
                  "three-month movement. The coefficient is estimated on eligible three-month returns. At "
                  "one month it is an ordinary one-lag monthly regression; at longer horizons the fit is direct."),
             subhead("The macro benchmark is a reduced-form Taylor proxy"),
             para("Taylor-rule forecasting specifications can include an output or unemployment gap. This "
                  "panel has no observed output gap, so the proxy uses the REER gap and the two differentials. "
                  "Optional macro gaps in those inputs use dated training medians. "
                  + add_link("Molodtsova and Papell (2012)", TAYLOR_PAPER) + "."),
             para("Random walk, direct AR, Taylor proxy and the currency mean have no credit inputs. "
                  "On the matched sample their predictions agree across credit modes up to numerical tolerance."),
         ]),
        ("Architecture", "Three compact networks, one forecast target",
         "Every network has one fully connected hidden layer with eight tanh units and one linear output.", [
             figure(architecture_figure(),
                    "Each model predicts the same standardized h-month target, then converts its forecast back to log percentage points.", 198),
             table(["Architecture", "Shared across currencies", "Parameters without credit", "Parameters with credit"], [
                 ("Shared", "All network weights", "113", "129"),
                 ("Embedding", "All hidden/output weights; two trained identity values per currency", "207", "223"),
                 ("Individual", "Only the dated input and target preprocessing", "4,407 across 39 nets", "5,031 across 39 nets"),
             ], [1.0, 2.0, 1.1, 1.1]),
             para("The shared model can learn a common nonlinear relationship without an identity input. "
                  "The embedding model learns two values for each currency and places them beside the macro "
                  "inputs, letting a common network respond differently for two currencies with identical observed inputs."),
             para("Individual nets route each row to its currency's own weights. The pooled shared and embedding "
                  "models allocate the same total training weight to each supported currency. An individual net "
                  "minimizes its own mean loss. The parameter totals count the full roster for each seed."),
             para("With credit enabled the model sees 14 inputs. Those are ten economic fields and four data flags. "
                  "With credit disabled it sees 12. The embedding model adds two dimensions to that input layer "
                  "and learns 78 identity values."),
         ]),
        ("Calibration", "Training budgets chosen before evaluation",
         "Validation chooses how long to train and which elastic-net penalty to use.", [
             figure(calibration_figure(calibration),
                    "Illustrated at three months with credit using seed 0. Dots mark each run's best epoch on the pre-2010 validation window.", 195),
             table(["Horizon / credit", "Currencies", "Train rows", "Val. rows", "Shared epochs", "Embed. epochs", "Indiv. epochs", "EN alpha / mix"],
                   cal_rows, [1.0, .86, .85, .83, .87, .88, .87, 1.0]),
             para("Each architecture's epoch budget is the median of its three best validation epochs. "
                  "Patience is 10 epochs and the calibration limit is 80. The plot shows equal-currency weighted "
                  "validation MSE in standardized target units. Elastic net chooses the smallest mean currency "
                  "validation RMSE among six penalties."),
             para("Dated neural fits use deterministic full-batch Adam with learning rate 0.01, L2 strength 0.001 "
                  "and gradient clipping at norm 5. Each origin starts with fresh seeded weights. The primary "
                  "forecast averages all three seeds (0, 1 and 2) before any error is computed."),
         ]),
    ]


def ablation_page(credit):
    core = credit.loc[credit.group.eq("all")]
    rows = []
    for model in LEARNED:
        values = core.loc[core.model.eq(model)].set_index("horizon")
        rows.append([MODELS[model], *[interval_text(values.loc[h]) for h in HORIZONS]])
    best = core.loc[core.point_difference.idxmin()]
    directional = core.loc[(core.low > 0) | (core.high < 0)]
    advanced = credit.loc[credit.group.eq("advanced") & credit.horizon.eq(3)].set_index("model")
    emerging = credit.loc[credit.group.eq("emerging_and_developing") & credit.horizon.eq(3)].set_index("model")
    model = best.model
    largest = core.loc[core.point_difference.idxmax()]
    own = core.loc[core.model.eq("nn_individual") & core.horizon.eq(12)].iloc[0]
    return "Results", "Did the USD credit series help?", "Matched feature ablation with the broad USD index retained in both fits.", [
        figure(credit_figure(credit), "Dots show the observed change. Lines show paired 95% calendar-block intervals. A negative change favors including credit.", 207),
        table(["Procedure", "1 month", "3 months", "12 months"], rows, [1.48, 1, 1, 1]),
        para(f"The smallest credit-on minus credit-off estimate is **{best.point_difference:+.3f}** for "
             f"{MODELS[model]} at {best.horizon} months. Its interval {interval_status(best.low, best.high)}. "
             f"The largest increase is **{largest.point_difference:+.3f}** for {MODELS[largest.model]} at "
             f"{largest.horizon} months, with an interval that {interval_status(largest.low, largest.high)}. "
             f"{len(directional)} of 12 intervals lie entirely on one side of zero."),
        para(f"At twelve months, credit improves the individual networks by {abs(own.point_difference):.3f}, "
             f"with an interval that {interval_status(own.low, own.high)}. "
             f"For {MODELS[model]} at three months the difference is "
             f"{interval_text(advanced.loc[model])} in advanced economies and "
             f"{interval_text(emerging.loc[model])} in emerging and developing economies."),
        para("The ablation removes the credit level and annual growth together. The comparison includes each "
             "mode's pre-2010 calibration and its ensuing dated re-estimation. It measures the value of using "
             "these two common predictors in the fitted procedures and leaves the exchange-rate basket signal in place."),
    ]


def breadth_page(currency):
    core = currency.loc[currency.seed.eq(-1) & currency.horizon.eq(3) & currency.credit]
    rows = []
    for model in LEARNED:
        sub = core.loc[core.model.eq(model)]
        ars = sub.loc[sub.currency.eq("ARS")].iloc[0]
        tail = sub.nsmallest(2, "rmse_ratio_vs_rw")
        rows.append([MODELS[model], f'{int(sub.rmse_ratio_vs_rw.lt(1).sum())}/{len(sub)}',
                     amount(sub.rmse_ratio_vs_rw.median()), amount(ars.rmse_ratio_vs_rw),
                     amount(sub.loc[~sub.currency.eq("ARS"), "rmse_ratio_vs_rw"].mean()),
                     ", ".join(f"{r.currency} {r.rmse_ratio_vs_rw:.3f}" for r in tail.itertuples())])
    shared = core.loc[core.model.eq("nn_shared")]
    def pooled_ratio(frame):
        return np.sqrt(np.dot(frame.n, frame.mse) / np.dot(frame.n, frame.rw_mse))

    with_ars = pooled_ratio(shared)
    without_ars = pooled_ratio(shared.loc[~shared.currency.eq("ARS")])
    return "Results", "How broadly are improvements shared?", "Three-month forecasts with credit, scored relative to each currency's own random walk.", [
        figure(ratio_distribution(currency),
               "One dot per currency and one diamond per group median. The dashed line marks equal RMSE with the no-change benchmark.", 228),
        table(["Procedure", "Wins", "Median ratio", "ARS ratio", "Mean ex-ARS", "Two lowest ratios"],
              rows, [1.7, .52, .68, .55, .82, 1.62]),
        para("The per-currency ratio makes a 5% improvement count equally across currencies. When raw pooled "
             "RMSE changes substantially but the relative measures and win count do not, gains may be concentrated "
             "in the series with the largest absolute movements."),
        para(f"The shared net's pooled RMSE ratio is **{with_ars:.3f}**. Excluding the Argentine peso score "
             f"raises it to **{without_ars:.3f}**. The mean ratio excluding ARS in the table also recomputes "
             "the score without refitting. Argentina is part of the primary comparison."),
        para("The currency CSV reports each currency's observation count, RMSE, MAE and out-of-sample R². "
             "A positive R² is exactly equivalent to an RMSE ratio below one when the random-walk error is positive."),
    ]


def period_page(period, annual):
    sub = period.loc[period.seed.eq(-1) & period.credit & period.group.eq("all") & period.horizon.eq(3)]
    periods = sub.period.drop_duplicates().tolist()
    rows = []
    for block in periods:
        b = sub.loc[sub.period.eq(block)].set_index("model")
        rows.append([str(block), count(b.loc["random_walk", "n"]),
                     *[amount(b.loc[m, RATIO]) for m in LEARNED]])
    yearly_shared = annual.loc[annual.seed.eq(-1) & annual.credit & annual.group.eq("all")
                               & annual.horizon.eq(3) & annual.model.eq("nn_shared")]
    yearly_wins = yearly_shared[RATIO].lt(1).sum()
    return "Results", "Does performance persist through time?", "Calendar diagnostics use the already generated forecasts and their original fit dates.", [
        figure(annual_figure(annual),
               "Mean currency error ratios in each origin year, with USD credit enabled. Values above the dashed line favor the random walk.", 272),
        table(["Origin block (3m)", "Rows", "Elastic net", "Shared", "Embedding", "Individual"], rows, [1.7, .74, .96, .83, .93, .83]),
        para(f"The three-month shared net has a ratio below 1.00 in **{yearly_wins} of {len(yearly_shared)}** "
             "origin years with credit. Each annual value uses the random-walk RMSE in that same year. "
             "A quiet year can have a small denominator. The final origin year is partial."),
        para("Long-horizon outcomes from neighboring origins overlap. A cluster of annual wins does not "
             "represent a corresponding count of independent events. The grouped-period table uses larger blocks; "
             "block scores and yearly scores compare forecasts generated once under the frozen specification."),
    ]


def seed_page(scores, intervals, seed_variation):
    spread = seed_variation.loc[seed_variation.group.eq("all")]
    rows = []
    comparisons = []
    for h, c in CASES:
        r = spread.loc[spread.horizon.eq(h) & spread.credit.eq(c)].set_index("model")
        rows.append([case_label(h, c), *[f"{amount(r.loc[m, 'min_ratio'])} to {amount(r.loc[m, 'max_ratio'])}" for m in NEURAL]])
        model, row = winner(scores, "all", h, c, NEURAL)
        part = intervals.loc[intervals.horizon.eq(h) & intervals.credit.eq(c) & intervals.group.eq("all")
                             & intervals.model.eq(model) & intervals.reference.eq("elastic_net")]
        if not part.empty:
            comparisons.append([case_label(h, c), MODELS[model], interval_text(part.iloc[0])])
    worst = spread.assign(width=spread.max_ratio-spread.min_ratio).nlargest(1, "width").iloc[0]
    blocks = [
        table(["Horizon / credit", "Shared net", "Embedding net", "Individual nets"], rows, [1, 1, 1, 1]),
        para(f"The largest observed three-seed range is **{worst.width:.3f}** for {MODELS[worst.model]} at "
             f"{worst.horizon} months with credit {credit_name(worst.credit).lower()}. Each range reports the "
             "minimum and maximum score of the separately fitted seeds. It describes sensitivity to initialization."),
        subhead("The paired comparison with elastic net"),
    ]
    if comparisons:
        blocks.append(table(["Horizon / credit", "Lowest-error neural net", "Neural minus elastic net [95% interval]"],
                            comparisons, [1.05, 1.7, 2.1]))
    else:
        blocks.append(para("The paired comparison table records the linear and nonlinear scores on the same forecast dates."))
    blocks += [
        para("The paired interval resamples synchronized calendar blocks across currencies and models. "
             "It describes sampling variation conditional on the forecasts, whereas seed ranges describe "
             "variation from changing starting weights while holding observed months fixed."),
        para("The best neural point estimate is chosen for display in the second table. The individual "
             "differences are descriptive across a searched set of horizon and credit cells. "
             "The ensemble is scored as an average of predictions, so its RMSE ratio can differ from the mean seed ratio."),
    ]
    return "Results", "How much do starting weights matter?", "Seed ranges and time-block intervals answer different reproducibility questions.", blocks


def inference_page(scores, cw, cw12):
    core = scores.loc[("all", 3, True), :]
    stats = cw.loc[cw.group.eq("all") & cw.horizon.eq(3) & cw.credit].set_index("model")
    long_hac = cw12.loc[cw12.horizon.eq(3) & cw12.credit].groupby("model").statistic.median()
    rows = []
    for model, label in MODELS.items():
        r = core.loc[model]
        d = stats.loc[model] if model in stats.index else None
        rate = f"{r.direction_accuracy:.1%}" if r.n_directional else "n/a"
        hits = f"{int(d.nominal_below_05)} / {int(d.holm_below_05)}" if d is not None and d.n_nominal_p else "n/a"
        rows.append([label, rate, count(r.n_directional),
                     "n/a" if d is None else amount(d.median_statistic, 2),
                     amount(long_hac.get(model, np.nan), 2), hits])
    en12 = scores.loc[("all", 12, True, "elastic_net")]
    return ("Inference", "Direction and the Clark-West diagnostic",
    "Sign accuracy concerns correct directions. Clark-West compares adjusted squared losses.", [
        table(["Procedure (3m, credit on)", "Sign rate", "Sign rows", "CW median, lag 2", "CW median, lag 12",
               "Nominal / Holm < 5%"], rows, [1.75, .75, .75, .91, .95, .95]),
        para("Sign accuracy counts matching directions only when both realized and forecast changes exceed "
             "1e-12 in absolute value. The random walk has no nonzero forecasts. At twelve months with credit, "
             f"elastic net gets **{en12.direction_accuracy:.1%}** of directions right across {count(en12.n_directional)} "
             f"rows while its mean currency RMSE ratio is **{en12[RATIO]:.3f}**. Directional accuracy ignores the size of an error; RMSE does not."),
        para("The Clark-West adjusted difference adds the squared gap between challenger and random-walk "
             "forecasts to the ordinary difference in squared errors. Positive values favor the challenger on "
             "the adjusted loss. HAC standard errors use a Bartlett kernel with lags of h minus 1, plus a "
             "fixed 12-month sensitivity. Calendar gaps preserve the time distance between observations."),
        para("The AR and Taylor regressions nest the zero forecast. Their one-sided reference tail areas "
             "are approximate, especially for recursive multi-step comparisons with several predictors. "
             "Holm correction is within a model, horizon and credit configuration across currencies. "
             "The adjusted statistics for elastic net and the neural nets are descriptive. "
             + add_link("Clark and West (2007)", "https://doi.org/10.1016/j.jeconom.2006.05.023") + "."),
        callout("The primary result uses unadjusted forecast errors. A positive adjusted statistic can occur "
                "even when a model has a worse realized RMSE than the no-change forecast."),
    ])


def validation_page(coverage, validation, fits, analysis):
    rows = []
    for h, c in CASES:
        entries = fits[(h, c)]
        audit = coverage.loc[coverage.horizon.eq(h)]
        rows.append([case_label(h, c), count(len(entries)),
                     count(audit.matched_eligible.sum()),
                     str(entries[0]["latest_training_endpoint"]), str(entries[-1]["latest_training_endpoint"])])
    settings = analysis["settings"]
    return ("Validation", "What was checked and what remains open",
    "Timing and accounting checks support the historical comparison. The data and training setup bound its scope.", [
        table(["Horizon / credit", "Dated fits", "Matched forecasts per model", "First fit's last training outcome",
               "Last fit's last training outcome"], rows, [1, .75, 1.15, 1.45, 1.45]),
        para(f"**{validation['passed']} focused automated checks passed** for network training, baseline regressions, "
             "data timing, matched support, and inference. The run also verifies matching truth rows across "
             "models and seeds, identical training target cutoff rules, and the arithmetic mean of seed forecasts."),
        para(f"Paired 95% intervals use {settings['reps']} moving-block resamples with "
             f"{settings['block_months']} calendar months per block, seed {settings['seed']}. "
             "Dates are resampled together across currencies and models to retain common shocks. "
             "Inference is conditional on the fitted forecasts and the chosen blocks."),
        subhead("Limits of the evidence"),
        para("The BIS inputs are revised and prior work has inspected parts of these historical periods. "
             "An assessment of live performance needs subsequent outcomes and historically available data vintages. "
             "Eligibility also uses a retrospective sample rule preventing targets from crossing pinned peg windows."),
        para("The compact networks have fixed width and a short pre-2010 calibration. A one-epoch budget, "
             "as chosen for the 12-month individual networks without credit, bounds what that fitted model can learn. "
             "The results apply to these procedures and the common input domain. Forecast errors represent "
             "prediction quality and do not measure returns after carry, costs or trading constraints."),
    ])


def conclusion_page(scores, intervals):
    lead, net = winner(scores, "all", 3, True, NEURAL)
    base, result = winner(scores, "all", 3, True, MODELS)
    selected = intervals.loc[intervals.model.eq(lead) & intervals.reference.eq("random_walk") &
                             intervals.horizon.eq(3) & intervals.credit & intervals.group.eq("all")].iloc[0]
    em = winner(scores, "emerging_and_developing", 3, True, NEURAL)
    ae = winner(scores, "advanced", 3, True, NEURAL)
    return ("Conclusion", "What to take from the comparison",
    "Historical forecasting skill depends on the procedure, the horizon and the economy group.", [
        callout(f"At three months with credit, the best full-panel score belongs to **{MODELS[base]}** "
                f"at **{result[RATIO]:.3f}**. The leading neural model is {MODELS[lead]} at **{net[RATIO]:.3f}**. "
                f"Its paired difference from no change is {interval_text(selected, 4)}. "
                f"That interval {interval_status(selected.low, selected.high)}."),
        para(f"The lowest neural ratios at that horizon and credit setting are {ae[1][RATIO]:.3f} in advanced "
             f"economies ({MODELS[ae[0]]}) and {em[1][RATIO]:.3f} in emerging and developing economies "
             f"({MODELS[em[0]]}). These group minima summarize historical results across architectures. "
             "For any intended use, compare the same fixed procedure across unseen forecast dates."),
        subhead("Reproduce from the project root"),
        table(["Command", "Purpose"], [
            ("python scripts/run_neural_project.py", "Prepare the matched panel, calibrate and resume or fit the six cases, then summarize."),
            ("python scripts/analyze_neural_project.py", "Generate period and seed diagnostics, credit effects, and paired intervals."),
            ("python scripts/build_neural_project_report.py", "Regenerate the PDF, detailed Markdown, figures and evidence hashes."),
        ], [2.0, 2.0]),
        para("The statistical bundle includes a manifest, matched predictions, per-currency and grouped scores, "
             "calibration histories, dated fit metadata, and coverage. The source settings are in config/neural_project.json "
             "and config/research_sample.json. Extended definitions are in docs/data/core_neural_methods_2026-12-01.md."),
        subhead("Data and method references"),
        para(add_link("BIS bilateral exchange rates", "https://data.bis.org/topics/XRU") + " · " +
             add_link("BIS effective exchange rates", "https://data.bis.org/topics/EER") + " · " +
             add_link("BIS global liquidity indicators", "https://data.bis.org/topics/GLI") + "."),
        para(add_link("Filippou, Rapach, Taylor and Zhou (2021), Exchange Rate Prediction with Machine Learning "
                      "and a Smart Carry Trade Portfolio", SMART_CARRY_PAPER) + ". " +
             add_link("Cheung, Chinn, Garcia Pascual and Zhang (2019), Exchange rate prediction redux",
                      PREDICTION_REDUX_PAPER) + "."),
        para(add_link("Clark and West (2007), Approximately Normal Tests for Equal Predictive Accuracy in Nested Models",
                      "https://doi.org/10.1016/j.jeconom.2006.05.023") + ". " +
             add_link("Molodtsova and Papell (2012), Taylor Rule Exchange Rate Forecasting During the Financial Crisis",
                      TAYLOR_PAPER) + "."),
    ])



def extra_error(ratio):
    return 100 * (ratio - 1)


def error_display(ratio, places=1):
    return f"{extra_error(ratio):+.{places}f}%"


def dot(ax, x, y, credit, color=ORANGE, size=52):
    ax.scatter(x, y, s=size, linewidth=1.8, edgecolors=color,
               facecolors=color if credit else "white", zorder=4)


def neutral_axis(ax, *, horizontal=False):
    anchor = ax.axhline if horizontal else ax.axvline
    anchor(0, color=GRAY, lw=1.05, zorder=2)
    ax.grid(axis="y" if horizontal else "x", color="#CFDBE0", alpha=.6)
    ax.set_axisbelow(True)


def lead_figure(scores):
    fig, ax = plt.subplots(figsize=(7.3, 3.65))
    neutral_axis(ax)
    for i, (h, c) in enumerate(CASES):
        model, s = winner(scores, "all", h, c, NEURAL)
        y = i + .35 * (i//2)
        value = extra_error(s[RATIO])
        label = {"nn_embedding": "Embedding", "nn_shared": "Shared", "nn_individual": "Individual"}[model]
        ax.hlines(y, 0, value, color="#E5B49C", linewidth=1.8, zorder=3)
        dot(ax, value, y, c)
        ax.annotate(f"{value:+.1f}%   {label}", (value, y), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=11, weight="bold")
    ax.set_yticks([i+.35*(i//2) for i in range(len(CASES))],
                  [f"{h}m  ·  Credit {credit_name(c).lower()}" for h, c in CASES])
    ax.invert_yaxis()
    ax.set_xlim(-.15, 8.8)
    ax.set_ylim(6.3, -.55)
    ax.set_xticks([0, 2, 4, 6, 8], ["0%", "+2%", "+4%", "+6%", "+8%"])
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("Extra forecast error compared with the random walk", labelpad=9)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=.228, right=.99, bottom=.19, top=.995)
    return save_figure(fig, "results_best_networks")


def architecture_error_figure(scores):
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 4.27), sharey=True)
    for model, ax, title in zip(NEURAL, axes, ("Shared", "Embedding", "Individual")):
        neutral_axis(ax, horizontal=True)
        for i, h in enumerate(HORIZONS):
            values = [extra_error(scores.loc[("all", h, c, model), RATIO]) for c in (False, True)]
            positions = [i-.12, i+.12]
            ax.plot(positions, values, color="#DDA78B", lw=1.5, zorder=3)
            for x, value, c in zip(positions, values, (False, True)):
                dot(ax, x, value, c, size=45)
            for value, c in zip(values, (False, True)):
                loc = i+(-.12 if not c else .12)
                label_offset = 12 if value == max(values) else -12
                ax.annotate(f"{value:+.1f}", (loc, value), xytext=(0, label_offset),
                            textcoords="offset points", ha="center",
                            va="center", fontsize=9, weight="bold")
        ax.set_title(title, fontweight="bold", fontsize=13, pad=12)
        ax.set_xlim(-.72, 2.90)
        ax.set_ylim(-.65, 17.8)
        ax.set_xticks(range(3), ["1m", "3m", "12m"])
        ax.set_yticks([0, 4, 8, 12, 16], ["0%", "+4%", "+8%", "+12%", "+16%"])
        ax.tick_params(length=0, pad=5)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Extra error vs random walk")
    fig.subplots_adjust(left=.12, right=.98, bottom=.10, top=.88, wspace=.16)
    return save_figure(fig, "results_architectures")


def credit_interval_figure(credit):
    fig, axes = plt.subplots(ncols=3, figsize=(7.3, 4.15), sharey=True, sharex=True)
    for ax, h in zip(axes, HORIZONS):
        sub = credit.loc[credit.group.eq("all") & credit.horizon.eq(h)].set_index("model").loc[list(LEARNED)]
        neutral_axis(ax)
        for y, (_, row) in enumerate(sub.iterrows()):
            color = TEAL if row.point_difference < 0 else ORANGE
            ax.hlines(y, 100*row.low, 100*row.high, linewidth=2.2, color=color)
            dot(ax, 100*row.point_difference, y, True, color, 46)
        ax.set_title("1 month" if h == 1 else f"{h} months", fontsize=13, fontweight="bold", pad=14)
        ax.set_xlim(-13.5, 20)
        ax.set_xticks([-10, 0, 10], ["−10", "0", "+10"])
        ax.tick_params(length=0, pad=6)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(LEARNED)), ["Elastic net", "Shared net", "Embedding net", "Individual nets"])
    axes[0].set_ylim(3.65, -.65)
    fig.supxlabel("Change in extra error vs random walk (percentage points)", fontsize=11, y=.035)
    fig.subplots_adjust(left=.23, right=.99, bottom=.17, top=.88, wspace=.11)
    return save_figure(fig, "results_credit_intervals")


def group_error_figure(scores):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.65), sharey=True, sharex=True)
    for group, ax, subtitle in zip(list(GROUPS)[1:], axes,
                                   ("Advanced · 16", "Emerging and developing · 23")):
        neutral_axis(ax)
        for i, h in enumerate(HORIZONS):
            m, row = winner(scores, group, h, True, NEURAL)
            value = extra_error(row[RATIO])
            label = "Embedding" if m == "nn_embedding" else "Shared" if m == "nn_shared" else "Individual"
            ax.hlines(i, 0, value, color="#E5B49C", linewidth=1.8, zorder=3)
            dot(ax, value, i, True, size=58)
            ax.annotate(f"{value:+.1f}%  {label}", (value, i), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=10, weight="bold")
        ax.set_title(subtitle, fontsize=12, fontweight="bold", pad=14)
        ax.set_xlim(-.14, 8.7)
        ax.set_yticks(range(3), ["1 month", "3 months", "12 months"])
        ax.set_xticks([0, 2, 4, 6, 8], ["0%", "+2%", "+4%", "+6%", "+8%"])
        ax.tick_params(length=0, pad=5)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylim(2.5, -.5)
    fig.supxlabel("Extra error vs each group's random walk", fontsize=11, y=.03)
    fig.subplots_adjust(left=.122, right=.99, bottom=.19, top=.87, wspace=.13)
    return save_figure(fig, "results_groups")


def currency_tiles(shared):
    fig, ax = plt.subplots(figsize=(7.30, 3.34))
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 6)
    ax.axis("off")
    for i, row in enumerate(shared.sort_values("currency").itertuples()):
        y, x = divmod(i, 7)
        improved = row.rmse_ratio_vs_rw < 1
        bg = "#D8EEEB" if improved else "#F7E5DB"
        fg = "#0B615C" if improved else "#90401D"
        patch = FancyBboxPatch((x+.055, 5.16-y), .89, .72, boxstyle="round,pad=.025,rounding_size=.09",
                               lw=.55, edgecolor=fg, facecolor=bg)
        ax.add_patch(patch)
        ax.text(x+.5, 5.52-y, row.currency, ha="center", va="center",
                fontsize=13, weight="bold", color=fg)
    fig.subplots_adjust(left=.002, right=.998, bottom=.015, top=.985)
    return save_figure(fig, "results_currency_tiles")


def metric_strip(*cards):
    return "metric_strip", cards


def draw_metric_strip(c, top, cards):
    gap = 9
    card_width = (WIDTH-gap*(len(cards)-1))/len(cards)
    height = 75
    if top-height < FLOOR:
        raise ValueError("Metric strip would overlap footer")
    for i, (value, label, color) in enumerate(cards):
        x = MARGIN+i*(card_width+gap)
        c.setFillColor(colors.HexColor(PALE))
        c.roundRect(x, top-height, card_width, height, 6, fill=1, stroke=0)
        draw_paragraph(c, value, x+12, top-8, card_width-24, 26, 28, color=color, bold=True)
        draw_paragraph(c, label, x+12, top-41, card_width-24, 9.3, 11.3, color=GRAY)
    return top-height-15


def results_pages(scores, intervals, credit, currency, validation):
    case_champions = [winner(scores, "all", h, c, MODELS)[0] for h, c in CASES]
    rw_wins = case_champions.count("random_walk")
    short = len([1 for h, c in CASES if scores.loc[("all", h, c), :].loc[list(NEURAL), RATIO].idxmax() == "nn_individual"])
    nn_below = sum(any(scores.loc[("all", h, c, model), RATIO] < 1 for h, c in CASES)
                   for model in NEURAL)
    rw_emde = intervals.loc[intervals.model.eq("elastic_net") & intervals.reference.eq("random_walk")
                            & intervals.group.eq("emerging_and_developing") & intervals.horizon.eq(3)
                            & intervals.credit].iloc[0]
    fmt_emde = f"{abs(100*rw_emde.point_difference):.2f}%"
    ci_emde = f"[{100*rw_emde.low:+.2f}, {100*rw_emde.high:+.2f}]"
    one_year = credit.loc[credit.group.eq("all") & credit.horizon.eq(12)].set_index("model")
    shared = currency.loc[currency.seed.eq(-1) & currency.credit & currency.horizon.eq(3)
                          & currency.model.eq("nn_shared")]
    shared_summary = scores.loc[("all", 3, True, "nn_shared")]
    shared_wins = int(shared.rmse_ratio_vs_rw.lt(1).sum())
    ex_ars = shared.loc[~shared.currency.eq("ARS")]
    omit_pooled = np.sqrt(np.dot(ex_ars.n, ex_ars.mse) / np.dot(ex_ars.n, ex_ars.rw_mse))
    direction = scores.loc[("all", 12, True, "elastic_net")]
    return [
        ("Results brief", "No network reduces average forecast error",
         "39 currencies · 1-, 3- and 12-month forecasts · Monthly historical evaluation from January 2010", [
             metric_strip((f"{rw_wins}/6", "Full-panel comparisons led by the random walk", GRAY),
                          (f"{nn_below}/{len(NEURAL)}", "Neural designs beating no change in any full-panel comparison", ORANGE)),
             figure(lead_figure(scores),
                    "Lowest-error neural architecture in each historical comparison. Open dots show credit off. Filled dots show credit on.", 244),
             callout("**How to read:** 0% means the same RMSE as the random walk. +5% means 5% higher error, measured by averaging each currency's own error ratio."),
             para("No change forecasts the current exchange rate at every horizon. Even the lowest-error "
                  "network stays above that reference in each case. The chart selects the lowest historical "
                  "error for display. The underlying forecasts use three preselected seeds, averaged before scoring."),
             para("USD credit helped some fits and hurt others. The results on the following pages show "
                  "where that happened and why lower pooled error in one case did not extend to most currencies."),
        ]),
        ("Results brief", "Separate networks usually have the highest error",
         f"The individual models finish last among the three neural architectures in {short} of 6 full-panel comparisons.", [
             figure(architecture_error_figure(scores),
                    "At each horizon, open dots show credit off and filled dots show credit on. Zero is the random-walk error.", 294),
             para("**Shared** learns one rule for all currencies. **Embedding** adds two learned values per "
                  "currency to a common rule. **Individual** fits a separate rule for each currency."),
             para("The embedding has the lowest neural error at one month in both credit modes and at "
                  "three months without credit. Its twelve-month error with credit is the highest of all the "
                  "neural configurations. At that horizon with credit, the simpler shared net has the lowest neural error."),
             callout("Pooling generally helps this particular compact model family. Architecture selection from "
                     "these historical rankings would need confirmation on new forecast dates."),
        ]),
        ("Results brief", "USD credit helps some models and hurts others",
         "Compare the same currencies and dates after adding the lagged USD credit level and annual growth.", [
             figure(credit_interval_figure(credit),
                    "Left of zero favors including credit. Right of zero favors leaving it out. Dots show the observed change and lines show paired 95% intervals.", 279),
             metric_strip((f"{100*one_year.loc['nn_shared', 'point_difference']:+.1f} pp", "12m shared net · interval crosses zero", TEAL),
                          (f"{100*one_year.loc['nn_individual', 'point_difference']:+.1f} pp", "12m individual nets · interval below zero", TEAL),
                          (f"{100*one_year.loc['nn_embedding', 'point_difference']:+.1f} pp", "12m embedding net · interval above zero", ORANGE)),
             para("At twelve months, credit lowers the shared network's extra error from "
                  f"{extra_error(scores.loc[('all', 12, False, 'nn_shared'), RATIO]):.1f}% to "
                  f"{extra_error(scores.loc[('all', 12, True, 'nn_shared'), RATIO]):.1f}% above no change. "
                  "The individual networks also improve; the embedding network gets worse. "
                  "None reaches the random walk. At one and three months, all displayed intervals cross zero."),
             para("Intervals use 300 paired resamples of 12-month calendar blocks and are conditional on the fitted forecasts. "
                  "The broad dollar index stays in both versions, and each version uses its own pre-2010 calibration."),
        ]),
        ("Results brief", "No neural model lowers average error in either group",
         "Best network with credit in each horizon, compared with no change within the same economy group.", [
             figure(group_error_figure(scores),
                    "Dots show the lowest historical neural error in each group and horizon. The appendix includes both credit settings and all benchmarks.", 253),
             para("All three networks have higher average currency error than no change in the advanced "
                  "and emerging/developing groups, with and without credit. The difference at three months is "
                  "smaller in emerging and developing economies."),
             callout(f"**Small linear exception.** At three months with credit, pooled elastic net reduces "
                     f"average error by only **{fmt_emde}** in emerging and developing economies. "
                     f"The paired interval is {ci_emde} percentage points and crosses zero."),
             para("The historical currency mean also has small point-estimate gains in that group at shorter "
                  "horizons. Group labels are used for reporting. The groups are evaluated using forecasts from the same panel-wide experiment."),
        ]),
        ("Results brief", f"Only {shared_wins} of 39 currencies improve",
         "Three-month shared network with credit. Every tile represents one currency's RMSE against its own random walk.", [
             figure(currency_tiles(shared), "Teal tiles have lower RMSE than no change. Orange tiles have equal or higher RMSE.", 215),
             metric_strip((error_display(shared_summary[RATIO]), "Mean relative error · each currency counts equally", ORANGE),
                          (error_display(shared.rmse_ratio_vs_rw.median()), "Median relative error · typical currency", ORANGE)),
             metric_strip((error_display(shared_summary.rmse_ratio_vs_rw), "Pooled error · all forecast rows", TEAL),
                          (error_display(omit_pooled), "Pooled error after omitting the Argentine peso score", ORANGE)),
             para("These scores use the same forecasts. Pooled errors give more weight to currencies with "
                  "bigger moves. Here the favorable pooled result depends on Argentina; it does not describe "
                  "most currencies. The mean relative error gives each currency equal weight."),
             para("Argentina stays in the primary results. The omission only recalculates the pooled score "
                  "from the other forecasts and leaves the fitted models intact."),
        ]),
        ("Results brief", "Correct direction is not enough",
         "Twelve-month elastic-net forecasts with credit illustrate the difference between getting the sign and the size right.", [
             metric_strip((f"{direction.direction_accuracy:.1%}", "Correct direction among eligible signs", TEAL),
                          (error_display(direction[RATIO]), "Average error vs no change", ORANGE)),
             para(f"Elastic net gets the direction right on {count(direction.n_direction_correct)} of "
                  f"{count(direction.n_directional)} scored signs. The random walk forecasts zero and therefore "
                  "has no sign score. A high correct-sign rate can coexist with larger forecast errors."),
             subhead("What the results support"),
             para("**Keep no change as the full-panel reference.** It has the lowest average currency error "
                  "at every tested horizon and in both credit settings."),
             para("**Treat credit as a model-specific input.** Its most pronounced twelve-month effects run in "
                  "opposite directions across networks. Neither improved network reaches the random walk."),
             para("**Fix the next model before testing new months.** Record its inputs, settings and evaluation "
                  "rule before those outcomes are known. These results apply to the compact networks, features "
                  "and historical sample tested here."),
             callout(f"**Confidence in the comparison:** {validation['passed']} focused checks passed. "
                     "Tuning uses data ending before 2010 and all models at a horizon see the same evaluation dates. "
                     "The data are revised BIS histories, so this is a historical simulation."),
        ]),
    ]


def appendix_matrix(scores, group, ax, *, label=True, mini=False):
    focus = np.array([[extra_error(scores.loc[(group, h, c, m), RATIO]) for h, c in CASES] for m in MODELS])
    im = ax.imshow(focus, aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "report_error", ["#B7DDD7", "#FAFAFA", "#AB4C24"]), norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=21))
    for i, j in np.ndindex(focus.shape):
        val = focus[i, j]
        ax.text(j, i, f"{val:+.2f}%" if val else "0.00%", ha="center", va="center",
                fontsize=9.7 if mini else 11.2, color="white" if val > 14 else INK)
    ax.set_yticks(range(len(MODELS)), list(MODELS.values()), fontsize=9.5 if mini else 11)
    ax.set_xticks(range(len(CASES)), [f"{h}m {credit_name(c).lower()}" for h, c in CASES], fontsize=9.7 if mini else 11)
    ax.tick_params(length=0, pad=7)
    ax.axvline(1.5, color="white", lw=2.8)
    ax.axvline(3.5, color="white", lw=2.8)
    ax.axhline(4.5, color="white", lw=2.8)
    if label:
        ax.set_title(GROUPS[group], fontsize=11.5, loc="left", pad=9, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def appendix_scores_figure(scores, groups):
    compact = len(groups) > 1
    fig, axes = plt.subplots(len(groups), 1, figsize=(7.3, 5.38 if compact else 4.2), squeeze=False)
    for group, ax in zip(groups, axes[:, 0]):
        appendix_matrix(scores, group, ax, label=compact, mini=compact)
    fig.subplots_adjust(left=.28, right=.998, top=.925 if compact else .965, bottom=.085, hspace=.49)
    return save_figure(fig, "appendix_groups" if compact else "appendix_panel")


def methods_appendix(scores, coverage, prepared, calibration, inputs, period, spread, cw, cw12, validation):
    old = method_pages(scores, coverage, prepared, calibration, inputs)
    sample, inputs_page, chrono = old[2:5]
    ref = conclusion_page(scores, pd.read_csv(BUNDLE/"conditional_intervals.csv"))
    network_rows = [
        ["Shared", "One MLP without currency ID", "113", "129"],
        ["Embedding", "One MLP plus two learned values per currency", "207", "223"],
        ["Individual", "Separate weights; common dated preprocessing", "4,407", "5,031"],
    ]
    period = period.loc[period.seed.eq(-1) & period.credit & period.group.eq("all") & period.horizon.eq(3)]
    period_rows = []
    for name, rows in period.groupby("period", sort=False):
        r = rows.set_index("model")
        period_rows.append([name, count(r.loc["random_walk", "n"]), *[amount(r.loc[m, RATIO]) for m in LEARNED]])
    spread = spread.loc[spread.group.eq("all")].set_index(["horizon", "credit", "model"])
    spread_rows = [[case_label(h, c), *[f"{spread.loc[(h, c, m), 'min_ratio']:.3f}–{spread.loc[(h, c, m), 'max_ratio']:.3f}" for m in NEURAL]]
                   for h, c in CASES]
    method_links = old[1][3][4:6]
    return [
        sample,
        inputs_page,
        (*chrono[:3], [*chrono[3][:-1], *method_links]),
        ("Models", "Benchmarks and neural model specifications",
         "The benchmarks are estimation alternatives. Every neural architecture uses one eight-unit tanh hidden layer and a linear output.", [
             old[5][3][0],
             table(["Neural design", "How weights are shared", "Parameters credit off", "Parameters credit on"],
                   network_rows, [1, 1.9, 1, 1]),
             para("Direct AR uses the trailing h-month change, so the 3- and 12-month forecasts are estimated "
                  "directly. The Taylor proxy uses rates, inflation and the REER gap. Output or unemployment gaps "
                  "can enter Taylor-rule forecasting models and are outside the available input set. "
                  + add_link("Molodtsova and Papell (2012)", TAYLOR_PAPER) + "."),
             para("Shared and embedding fits weight currencies equally in training. Individual nets minimize "
                  "their own mean loss. Parameter counts cover 39 currencies per seed. Elastic net and the "
                  "shared network use the same 12 or 14 transformed inputs, including four data-quality flags."),
        ]),
        old[7],
        ("Full results", "All model scores on the full panel", "Percentage difference in average currency RMSE relative to the random walk.", [
            figure(appendix_scores_figure(scores, ("all",)),
                   "Zero indicates the same error. Positive values in orange indicate higher error, and negative values in teal indicate lower error.", 330),
            para("Compute each currency's root mean squared error across matched months, divide by its random-walk "
                 "RMSE and average those ratios equally. Report the percentage difference from 1.00. "
                 "The random walk forecasts zero cumulative return. A value of +2.44% means average proportional error is 2.44% higher."),
            para("The detailed summary contains unscaled RMSE and MAE, pooled error, direction counts and mean "
                 "and median currency R². The per-currency R² is 100 × (1 minus model MSE divided by no-change MSE). "
                 "All currency errors use the same realized return at the same origin for each model and seed."),
        ]),
        ("Full results", "All model scores by economy group", "Static IMF economy groups provide two views of the same forecasts.", [
            figure(appendix_scores_figure(scores, tuple(GROUPS)[1:]),
                   "Percent differences from the random walk across 16 advanced and 23 emerging/developing currencies. The scale applies to both matrices.", 401),
            para("The small negative entries in the emerging/developing block belong to elastic net and "
                 "the currency mean. Identifying a small score advantage from these historical rows leaves "
                 "uncertainty about its reliability and ability to carry forward."),
        ]),
        ("Stability", "Performance across dates and starting weights", "Historical origins from January 2010. Values here are RMSE ratios with 1.00 representing no change.", [
            subhead("Three-month period scores with credit"),
            table(["Origins", "Rows", "Elastic net", "Shared", "Embedding", "Individual"], period_rows,
                  [1.16, .61, .9, .78, .90, .84]),
            para("Ratios are calculated within each block from forecasts made by the original dated fits. "
                 "Neighboring long-horizon outcomes share months, and the final year has partial support."),
            subhead("Neural score ranges across three initializations"),
            table(["Horizon / credit", "Shared net", "Embedding net", "Individual nets"], spread_rows, [1, 1, 1, 1]),
            para("Seed ranges compare separate seeded fits. They measure sensitivity to initialization. "
                 "The primary result uses the arithmetic mean of the three forecasts before scoring. The "
                 "12-month individual model without credit trains for one epoch, the choice made before 2010."),
        ]),
        (*inference_page(scores, cw, cw12)[:3], [
            *inference_page(scores, cw, cw12)[3][:-1],
            callout(f"**Scope:** {validation['passed']} targeted checks cover chronology, matched rows and model "
                    "accounting. Dated fits honor release lags on revised histories. The repeated historical evaluation "
                    "and pre-2010 budget choices bound the conclusions. Forecast error here excludes carry and trading costs."),
        ]),
        (ref[0], "References and reproduction", "Configuration, model fits and evaluation artifacts are recorded under the project root.", [
            *ref[3][2:],
            para("Published artifacts include exact forecast-level predictions, currency metrics, dated fits, "
                 "paired inference outputs and SHA-256 manifests for the source and rendered report."),
        ]),
    ]

def checked_inputs():
    manifest = read_json(BUNDLE / "manifest.json")
    analysis = read_json(BUNDLE / "analysis_manifest.json")
    validation = read_json(VALIDATION)
    if analysis["fit_manifest_sha256"] != sha256(BUNDLE / "manifest.json"):
        raise ValueError("The analysis refers to a different fit manifest")
    if validation["errors"] or validation["failures"]:
        raise ValueError("Validation recorded a failure")
    for path, records in [
        (ROOT, manifest["source_and_fit_sha256"]),
        (ROOT, manifest["analysis_implementation_sha256"]),
        (ROOT, manifest["case_manifests"]),
        (ROOT, analysis["implementation_sha256"]),
        (ROOT, validation["tested_source_sha256"]),
        (BUNDLE, manifest["outputs"]),
        (BUNDLE, analysis["outputs"]),
    ]:
        for name, digest in records.items():
            if sha256(path / name) != digest:
                raise ValueError(f"Stale or changed result dependency: {path / name}")
    calibration, fits = {}, {}
    for h, c in CASES:
        case = BUNDLE / f"h{h}_credit{int(c)}"
        marker = read_json(case / "complete.json")
        for name in ("calibration.json", "fits.json"):
            if sha256(case / name) != marker["outputs"][name]:
                raise ValueError(f"Stale calibration or fit metadata: {case / name}")
        calibration[h, c] = read_json(case / "calibration.json")
        fits[h, c] = read_json(case / "fits.json")
    return manifest, analysis, validation, calibration, fits


def render_and_record(pages, manifest, validation, analysis):
    RENDERED.mkdir(parents=True, exist_ok=True)
    for pattern in ("page-*.png", "review-*.png"):
        for stale in RENDERED.glob(pattern):
            stale.unlink()
    doc = pdfium.PdfDocument(str(PDF))
    if len(doc) != NUM_PAGES:
        raise ValueError(f"Expected {NUM_PAGES} report pages, got {len(doc)}")
    raster_paths = []
    for n, (_, title, _, _) in enumerate(pages, 1):
        page = doc[n-1]
        text_page = page.get_textpage()
        searchable = " ".join(text_page.get_text_range().split())
        if title not in searchable or f"{n:02d} / {NUM_PAGES}" not in searchable:
            raise ValueError(f"Missing expected text on page {n}")
        path = RENDERED / f"page-{n:02d}.png"
        bitmap = page.render(scale=1.55)
        bitmap.to_pil().save(path)
        bitmap.close()
        raster_paths.append(path)
        text_page.close()
        page.close()
    doc.close()
    for start in range(0, NUM_PAGES, 6):
        contact = Image.new("RGB", (906, 804), "#D7E3E7")
        for i, path in enumerate(raster_paths[start:start+6]):
            with Image.open(path) as current:
                current.thumbnail((286, 370))
                x, y = 8+302*(i%3), 7+402*(i//3)
                contact.paste(current, (x, y))
                ImageDraw.Draw(contact).text((x+2, y+374), f"Page {start+i+1:02d}", fill=INK)
        contact.save(RENDERED / f"review-{start//6+1}.png")
    figures = {str(block[1][0].relative_to(ROOT)): sha256(block[1][0])
               for _, _, _, blocks in pages for block in blocks if block[0] == "figure"}
    evidence = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fit_manifest_sha256": sha256(BUNDLE / "manifest.json"),
        "fit_fingerprint": manifest["fingerprint"],
        "analysis_manifest_sha256": sha256(BUNDLE / "analysis_manifest.json"),
        "analysis_settings": analysis["settings"],
        "validation_sha256": sha256(VALIDATION),
        "focused_tests_passed": validation["passed"],
        "report_sha256": sha256(MD),
        "pdf_sha256": sha256(PDF),
        "pdf_pages": len(raster_paths),
        "rendering_engine": "PDFium (pypdfium2)",
        "rendered_page_sha256": {r.name: sha256(r) for r in raster_paths},
        "builder_sha256": sha256(Path(__file__)),
        "figures": figures,
    }
    (ASSETS / f"{PREFIX}_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    def csv(filename):
        return pd.read_csv(BUNDLE / filename)

    manifest, analysis, validation, calibration, fits = checked_inputs()
    ASSETS.mkdir(parents=True, exist_ok=True)
    summary = csv("summary.csv")
    scores = summary.loc[summary.seed.eq(-1)].set_index(["group", "horizon", "credit", "model"]).sort_index()
    coverage = csv("coverage.csv")
    intervals = csv("conditional_intervals.csv")
    inputs = pd.read_parquet(BUNDLE / "inputs.parquet")
    credit = csv("credit_effect.csv")
    currency = csv("currency_metrics.csv")
    pages = results_pages(scores, intervals, credit, currency, validation)
    pages.extend(methods_appendix(scores, coverage, read_json(BUNDLE / "prepared.json"), calibration, inputs,
                                  csv("period_summary.csv"), csv("seed_variation.csv"), csv("cw_summary.csv"),
                                  csv("clark_west_hac12.csv"), validation))
    write_report(pages)
    render_and_record(pages, manifest, validation, analysis)
    print(f"Built and rendered {NUM_PAGES} pages at {PDF}")


if __name__ == "__main__":
    main()
