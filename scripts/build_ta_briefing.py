"""Create a TA discussion brief from the verified, frozen FX results."""

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("neural_report", ROOT / "scripts/build_neural_project_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

PREFIX = "ta_briefing_2026-12-01"
PDF = ROOT / "output/pdf" / f"fx_{PREFIX}.pdf"
MD = ROOT / "docs/reports" / f"{PREFIX}.md"
EVIDENCE = report.ASSETS / f"{PREFIX}_evidence.json"
RENDERED = ROOT / "tmp/pdfs" / PREFIX
WIDTH, MARGIN = report.WIDTH, report.MARGIN
PAGE_COUNT = 7
FIGURES = {}
WEEKLY = {}


def helper(name):
    module_spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def compact_tiles(currency):
    return FIGURES['currencies']


def p(text):
    return "paragraph", text


def note(text):
    return "note", text


def pages(scores, intervals, currency, validation):
    def existing(name):
        return FIGURES.get(name, report.ASSETS / f"{report.PREFIX}_{name}.png")

    shared = currency.loc[currency.seed.eq(-1) & currency.credit & currency.horizon.eq(3)
                          & currency.model.eq("nn_shared")]
    assert len(shared) == 39 and shared.currency.nunique() == 39
    wins = int(shared.rmse_ratio_vs_rw.lt(1).sum())
    shared_summary = scores.loc[("all", 3, True, "nn_shared")]
    ex_ars = shared.loc[~shared.currency.eq("ARS")]
    omit_pooled = report.np.sqrt(report.np.dot(ex_ars.n, ex_ars.mse) /
                               report.np.dot(ex_ars.n, ex_ars.rw_mse))
    nn_below = sum(any(scores.loc[("all", h, c, m), report.RATIO] < 1
                       for h, c in report.CASES) for m in report.NEURAL)
    rw_wins = sum(report.winner(scores, "all", h, c, report.MODELS)[0] == "random_walk"
                  for h, c in report.CASES)
    individual_last = sum(scores.loc[("all", h, c), :].loc[list(report.NEURAL), report.RATIO]
                          .idxmax() == "nn_individual" for h, c in report.CASES)
    emde = intervals.loc[intervals.model.eq("elastic_net") & intervals.reference.eq("random_walk")
                         & intervals.group.eq("emerging_and_developing")
                         & intervals.horizon.eq(3) & intervals.credit].iloc[0]
    group_rows = []
    for group, label in [("advanced", "Advanced (16)"),
                         ("emerging_and_developing", "Emerging/developing (23)")]:
        group_rows.append([label] + [report.error_display(
            report.winner(scores, group, h, True, report.NEURAL)[1][report.RATIO])
            for h in report.HORIZONS])
    direction = scores.loc[("all", 12, True, "elastic_net")]
    return [
        ("01 / WEEKLY TAKEAWAY", "No broad forecasting gain established",
         "30 November–1 December: policy and clustering checks, followed by the core neural experiment. The chart below shows the neural result.", [
            report.metric_strip((f"{rw_wins}/6", "Core experiment: full-panel comparisons led by no change", report.GRAY),
                                (f"{nn_below}/3", "Neural designs beating it in any full-panel comparison", report.ORANGE)),
            report.figure(existing("results_best_networks"),
                          "Best neural design in each case. Positive bars mean higher error than no change. Colors identify the network consistently across charts.", 210),
            report.callout("**Neural scoring rule:** compute each currency's model RMSE / no-change RMSE, "
                           "average the ratios equally, then express the difference from 1 as a percentage. +5% means 5% more error."),
            report.table(["Work reviewed", "Finding"], [
                ["Policy / interactions", "Dated policy additions and two stress interactions did not lower average error against their matched controls."],
                ["Clustering / features", "Shared selection plus grouped Ridge improves on pooled Ridge, but not the historical mean. Longer-window gains depend on a few currencies."],
                ["Core neural models", "No change leads all six full-panel comparisons. No neural design lowers average normalized error in either economy group."],
            ], [1, 4.4]),
            note("Two different experiments: the feature screen uses three-month block forecasts from 2017 and mean absolute currency RMSE; the neural run uses monthly expanding fits from 2010 and mean currency RMSE ratios. Compare models within each experiment."),
        ]),
        ("02 / WHAT WAS DONE", "What we did, step by step",
         "From the currency panel to monthly forecasts: the completed work behind the results.", [
            ("step", ("1", "Reused and audited the monthly dataset",
                      "Used existing FX and macro histories for 39 currencies: 16 advanced and 23 emerging/developing. Retained USD-peg and dated Argentina/China/Malaysia exclusions. Built 1-, 3- and 12-month targets within uninterrupted FX histories. No new predictor data was collected this week.")),
            ("step", ("2", "Lagged inputs and handled missing data",
                      "Used past FX changes and volatility, the REER gap, rate and inflation gaps, and the broad USD index. Applied fixed reference lags to macro inputs and a two-quarter lag to USD credit. Filled missing values from training data and kept availability flags.")),
            ("step", ("3", "Compared baselines and three network designs",
                      "Compared five baseline procedures with shared, embedding and individual networks. All networks used identical inputs, with credit on and off. Pre-2010 validation selected penalties and training epochs; neural forecasts average three preselected seeds.")),
            ("step", ("4", "Replayed each month from January 2010",
                      "At each forecast date, trained only on rows whose outcomes were already complete. Refit preprocessing and models on the expanding past, then predicted forward. Every procedure and credit mode uses matched training and scoring rows.")),
            ("step", ("5", "Scored results and checked the interpretation",
                      "Compared errors, correct directions and currency wins across six horizon/credit settings, separately for advanced and emerging/developing currencies. Added paired time-block intervals, overlap-aware Clark-West diagnostics, seed comparisons and a scoring-only Argentina omission.")),
            report.figure(existing("target_timeline"),
                          "Three-month example: the January forecast uses completed outcomes; its own April outcome is scored later.", 145),
            report.callout(f"**What this run establishes:** a checked comparison of the original economic inputs and compact models. "
                           f"{validation['passed']} focused checks passed. Clustering, RFE and retrospective regime labels "
                           "are excluded; revised BIS histories make this a historical simulation."),
            report.table(["Professor's follow-ups", "Status"], [
                ["Windows / noise", "Nine-month primary correlations; 6/12/18-month checks. Routing and limited selector noise refits completed separately."],
                ["Exogenous policies", "Reused 42 public records across 16 currencies (14 in the forecast roster). Coverage remains incomplete."],
                ["Still open", "Intervention/independent-vs-Fed moves, IMF/debt and political features; real-time vintages; joint-currency neural comparison."],
            ], [1.3,4]),
        ]),
        ("03 / ARCHITECTURES AND GROUPS", "Separate networks usually perform worse",
         f"Separate currency networks have the highest error among the three neural designs in {individual_last} of 6 comparisons.", [
            report.figure(existing("results_architectures"),
                          "Extra error vs no change. Network colors stay fixed. Hatched bars: credit off; solid bars: credit on. Same scale in every panel.", 252),
            p("**Shared:** one rule for all currencies. **Embedding:** a common rule plus two learned values per currency. "
              "**Individual:** a separate model per currency. All use eight tanh hidden units; forecasts average three preselected seeds."),
            report.subhead("Neither economy group shows a neural win"),
            report.table(["Best network, credit on", "1 month", "3 months", "12 months"],
                         group_rows, [2.1, 1, 1, 1]),
            p(f"A small linear exception is emerging/developing elastic net at three months with credit: "
              f"**{abs(100*emde.point_difference):.2f}% lower average error**. Its paired 95% interval "
              f"[{100*emde.low:+.2f}, {100*emde.high:+.2f}] percentage points crosses zero. "
              "The historical mean also has tiny short-horizon gains in this group."),
            report.callout("**Scope of the result:** these compact configurations did not beat no change on average. "
                           "At twelve months without credit, pre-2010 validation selected only one training epoch "
                           "for the individual networks. This does not rule out better neural configurations."),
        ]),
        ("04 / USD CREDIT", "Credit helps some models and hurts others",
         "Adding two lagged credit inputs changes the fitted procedure. The broad dollar index stays in both versions.", [
            p("**Why test credit?** The original project brief explicitly asks for forecasts with and without "
              "dollar credit. The intended signal is global dollar financing conditions; the on/off test checks "
              "whether that information improves predictions beyond the other inputs. The main goal remains beating no change."),
            report.figure(existing("results_credit_intervals"),
                          "Left of zero: credit helps. Right of zero: credit hurts. Lines are paired 95% intervals from 300 resamples of 12-month calendar blocks.", 254),
            report.table(["12-month network", "Error without credit", "Error with credit", "Change"], [
                [{"nn_shared": "Shared", "nn_embedding": "Embedding", "nn_individual": "Individual"}[m],
                 report.error_display(scores.loc[("all", 12, False, m), report.RATIO]),
                 report.error_display(scores.loc[("all", 12, True, m), report.RATIO]),
                 f"{100*(scores.loc[('all', 12, True, m), report.RATIO]-scores.loc[('all', 12, False, m), report.RATIO]):+.1f} pp"]
                for m in report.NEURAL], [1.4, 1.4, 1.4, .85]),
            report.callout("**Concrete example:** the shared network falls from 7.2% extra error to 3.6% extra error. "
                           "Credit helps that fit, but it still loses to no change and its interval crosses zero."),
            p("At twelve months, the individual-network interval lies below zero and the embedding interval "
              "lies above zero. At one and three months, every displayed interval crosses zero. "
              "There is no consistent credit benefit across architectures and horizons."),
            note("Intervals condition on saved forecasts; they do not include the uncertainty of refitting models. "
                 "Each credit mode has its own pre-2010 calibration. This is a historical simulation using revised BIS data."),
            note("Clark-West uses calendar-aware HAC for overlapping outcomes, with a 12-month lag sensitivity. "
                 "Approximate nominal references apply only to the nested AR/Taylor regressions; neural and elastic-net statistics are descriptive."),
        ]),
        ("05 / CLUSTERING AND POLICY SCREEN", "Longer-window gains are concentrated",
         "Separate three-month development screen: 4,172 matched currency-month observations in three blocks from 2017 to 2026.", [
            report.figure(FIGURES['weekly_screen'],
                          "Change in mean currency RMSE versus the historical mean, in log-percentage-point units. Negative is better. Omitting Argentina changes scoring only; every fit retains it.", 195),
            report.table(["Procedure", "RMSE", "MAE", "Wins vs mean"], [
                [r['label'],f"{r['rmse']:.3f}",f"{r['mae']:.3f}",
                 '--' if r['model']=='currency_mean' else f"{r['currency_wins_vs_mean']}/39"]
                for r in WEEKLY['screen_comparison']], [2.4,1,1,1.4]),
            p(f"**Primary grouping check:** shared feature selection plus grouped Ridge lowers RMSE versus pooled selection "
              f"by {abs(WEEKLY['grouped_minus_pooled']['rmse_difference']):.3f}, but its paired interval "
              f"[{WEEKLY['grouped_minus_pooled']['conditional_block_low']:+.3f}, "
              f"{WEEKLY['grouped_minus_pooled']['conditional_block_high']:+.3f}] crosses zero. It still trails the historical mean."),
            p("**Longer windows:** the 18-month candidates lower average RMSE slightly, but raise MAE, "
              "improve only 9–12 of 39 currencies, and lose the RMSE advantage when Argentina's score is omitted. "
              "Do not replace the nine-month primary specification after inspecting these results."),
            note(f"Routing-noise refits range from {WEEKLY['routing_noise_rmse_range'][0]:.3f} to "
                 f"{WEEKLY['routing_noise_rmse_range'][1]:.3f} RMSE. Two separate selector refits retain 8/10 features each. "
                 "Stable forecast error does not establish a unique feature explanation or full-pipeline robustness."),
            report.callout("**Still unanswered:** grouped scalar Ridge does not test joint-currency neural forecasting. "
                           "The current shared network pools weights across currency rows; it does not receive the "
                           "full panel of other currencies' histories. The synchronized multi-output handoff remains untested."),
        ]),
        ("06 / INTERPRETATION AND NEXT STEPS", "A pooled gain can hide broad losses",
         f"Three-month shared network with credit: only {wins} of 39 currencies have lower error than their own no-change forecast.", [
            report.figure(compact_tiles(shared),
                          "Teal: lower RMSE. Orange: equal or higher RMSE. Each tile is one currency.", 132),
            report.metric_strip((report.error_display(shared_summary[report.RATIO]), "Mean relative error; equal currency weights", report.ORANGE),
                                (report.error_display(shared.rmse_ratio_vs_rw.median()), "Median relative error; typical currency", report.ORANGE)),
            report.metric_strip((report.error_display(shared_summary.rmse_ratio_vs_rw), "Pooled error; all forecast rows", report.TEAL),
                                (report.error_display(omit_pooled), "Pooled error after excluding Argentina's score", report.ORANGE)),
            p("Pooled errors give more weight to currencies with bigger moves. The small pooled win depends "
              "on Argentina; it does not describe most currencies. Argentina remains in the primary results. "
              "This omission changes scoring only; the forecasts are unchanged."),
            report.callout(f"**Direction is a different question:** twelve-month elastic net with credit gets "
                           f"{direction.direction_accuracy:.1%} of signs right ({int(direction.n_direction_correct):,}/{int(direction.n_directional):,}), "
                           f"yet has {report.extra_error(direction[report.RATIO]):.1f}% more average error. "
                           "No change predicts zero, so it has no direction score."),
            report.subhead("Recommended next decisions"),
            p("**1. Keep the negative core result.** Report the tested compact models, matched samples, group exceptions and uncertainty. A random walk that wins is a valid project outcome."),
            p("**2. Resolve the architecture question.** If clustering is meant to improve joint forecasts, predefine one synchronized all-currency versus grouped comparison. Use training-only learning curves to check the capacity and training budget first."),
            p("**3. Fix timing and evaluation before adding features.** Complete dated policy coverage and document release availability. Previously inspected historical months are development evidence; agree genuinely new outcomes for confirmation."),
        ]),
        ("07 / REFERENCE GUIDE", "What the model labels mean",
         "Plain-language definitions, architecture and formulas. Each design is tested with and without USD credit.", [
            report.subhead("Credit on / off: which information enters?"),
            p("**Off:** use the original economic inputs, excluding USD credit. **On:** add the log USD credit stock "
              "and its annual growth, both lagged two quarters. Other inputs and training/scoring rows stay the same; "
              "refit and calibrate each version. Off means credit information is omitted, not that credit is zero."),
            ("formula", "x_on = [x_off, log(C[q-2]), 100 * (log(C[q-2]) - log(C[q-6]))]"),
            note("C is the USD credit stock; q is the quarter containing the forecast month. The second credit input compares the lagged stock with its value four quarters earlier. Brackets mean join the inputs."),
            report.subhead("Shared network: one rule learned across currencies"),
            p("All currencies contribute training data to one network. It receives economic inputs without a currency ID. "
              "Identical inputs therefore produce identical predictions, regardless of the currency name."),
            ("formula", "y_hat[i,t,h] = f_theta(x[i,t])"),
            report.subhead("Embedding network: one rule plus currency identity"),
            p("One common network also receives two learned numbers for each currency. This lets it treat currencies "
              "differently while learning from the whole panel. The two numbers are learned from training data, not preset economic labels."),
            ("formula", "y_hat[i,t,h] = f_theta([x[i,t], e_i]),  e_i has 2 learned values"),
            report.subhead("Individual networks: a separate rule for each currency"),
            p("Each currency's network learns from that currency's own training rows. Neural weights are not shared. "
              "The networks still use the common preprocessing and training-budget rules described earlier."),
            ("formula", "y_hat[i,t,h] = f_theta_i(x[i,t])"),
            report.subhead("Inside each network: eight hidden units"),
            ("formula", "inputs z  ->  8 tanh units  ->  1 linear forecast"),
            ("formula", "f(z) = b_out + w_out^T tanh(W z + b_hidden)"),
            note("i = currency; t = forecast month; h = 1, 3 or 12 months. x = economic inputs; theta = learned weights; "
                 "e_i = currency embedding. T means transpose. Formulas describe a single fit in scaled target units; "
                 "forecasts are converted back and averaged across three seeds. Each horizon and credit mode has its own fitted models."),
            ("math", r"r_i=\frac{\mathrm{RMSE}_{i,\mathrm{model}}}{\mathrm{RMSE}_{i,\mathrm{RW}}},\quad E(\%)=100\,\overline{(r_i-1)},\quad \overline{R^2_{\mathrm{OOS}}}(\%)=100\,\overline{(1-r_i^2)}"),
            note("The error metric is lower-is-better; out-of-sample R-squared against no change is higher-is-better. "
                 "Compute R-squared separately for each currency before averaging. Do not square the average RMSE ratio."),
        ]),
    ]


def write(pages):
    assert len(pages) == PAGE_COUNT
    return helper('ta_briefing_latex').write(pages, ROOT, PDF, MD, PREFIX)


def main():
    manifest, analysis, validation, _, _ = report.checked_inputs()
    WEEKLY.update(helper('review_weekly_results').run())
    full_evidence = report.read_json(report.ASSETS / f"{report.PREFIX}_evidence.json")
    preserved = {path: report.sha256(path) for path in (report.PDF, report.MD,
                 report.ASSETS / f"{report.PREFIX}_evidence.json")}
    for name, digest in full_evidence["figures"].items():
        assert report.sha256(ROOT / name) == digest, name
    summary = report.pd.read_csv(report.BUNDLE / "summary.csv")
    scores = summary.loc[summary.seed.eq(-1)].set_index(["group", "horizon", "credit", "model"]).sort_index()
    visuals = helper('ta_briefing_visuals')
    FIGURES.update(visuals.generate(scores, report.pd.read_csv(report.BUNDLE / 'credit_effect.csv'),
                                   report.pd.read_csv(report.BUNDLE / 'currency_metrics.csv'),
                                   report.ASSETS, PREFIX, report.RATIO))
    FIGURES['weekly_screen']=visuals.weekly_screen(WEEKLY,report.ASSETS,PREFIX)
    content = pages(scores, report.pd.read_csv(report.BUNDLE / "conditional_intervals.csv"),
                    report.pd.read_csv(report.BUNDLE / "currency_metrics.csv"), validation)
    tex_source, tex_log = write(content)
    RENDERED.mkdir(parents=True, exist_ok=True)
    doc = report.pdfium.PdfDocument(str(PDF))
    assert len(doc) == PAGE_COUNT
    rendered = []
    page_words = []
    for i, (_, title, _, _) in enumerate(content):
        page = doc[i]
        text_page = page.get_textpage()
        text = " ".join(text_page.get_text_range().split())
        assert title in text and f"{i+1} / {PAGE_COUNT}" in text
        page_words.append(len(text.split()))
        bitmap = page.render(scale=1.65)
        path = RENDERED / f"page-{i+1:02d}.png"
        bitmap.to_pil().save(path)
        rendered.append(path)
        bitmap.close()
        text_page.close()
        page.close()
    doc.close()
    for path, digest in preserved.items():
        assert report.sha256(path) == digest, f"Full report was modified: {path}"
    figures = {str(b[1][0].relative_to(ROOT)): report.sha256(b[1][0])
               for _, _, _, blocks in content for b in blocks if b[0] == "figure"}
    evidence = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_pages": PAGE_COUNT,
        "page_words": page_words,
        "fit_manifest_sha256": report.sha256(report.BUNDLE / "manifest.json"),
        "analysis_manifest_sha256": report.sha256(report.BUNDLE / "analysis_manifest.json"),
        "validation_sha256": report.sha256(report.VALIDATION),
        "focused_tests_passed_in_frozen_study": validation["passed"],
        "models_refitted": False,
        "full_report_preserved": {str(p.relative_to(ROOT)): h for p, h in preserved.items()},
        "source_report_builder_sha256": report.sha256(ROOT / "scripts/build_neural_project_report.py"),
        "builder_sha256": report.sha256(Path(__file__)),
        "typesetting_engine": "pdfLaTeX",
        "plotting_library": "seaborn " + visuals.sns.__version__,
        "network_colors": visuals.PALETTE,
        "latex_source_sha256": report.sha256(tex_source),
        "latex_log_sha256": report.sha256(tex_log),
        "helper_sha256": {name: report.sha256(ROOT / 'scripts' / name)
                          for name in ('ta_briefing_latex.py', 'ta_briefing_visuals.py','review_weekly_results.py')},
        "weekly_review_sha256":report.sha256(ROOT/'docs/reports/assets/weekly_review_2026-12-01.json'),
        "pdf_sha256": report.sha256(PDF),
        "markdown_sha256": report.sha256(MD),
        "figures": figures,
        "rendered_pages": {str(p.relative_to(ROOT)): report.sha256(p) for p in rendered},
    }
    EVIDENCE.write_text(json.dumps(evidence, indent=2)+"\n")
    print(f"Built and rendered {len(rendered)} pages: {PDF}")
    print(f"Words per page: {page_words}")


if __name__ == "__main__":
    main()
