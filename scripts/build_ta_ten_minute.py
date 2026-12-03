"""Four-page, ten-minute meeting version; preserve the detailed reports."""
from pathlib import Path
from datetime import datetime,timezone
import json
import re
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
PREFIX='ta_10min_2026-12-01'
PDF=ROOT/'output/pdf'/f'fx_{PREFIX}.pdf'
MD=ROOT/'docs/reports'/f'{PREFIX}.md'
NOTES=ROOT/'docs/reports'/f'{PREFIX}_notes.md'


def main():
    spec=importlib.util.spec_from_file_location('revision',ROOT/'scripts/build_ta_revision.py')
    revision=importlib.util.module_from_spec(spec);spec.loader.exec_module(revision)
    base=revision.module('build_ta_briefing');r=base.report
    r.checked_inputs()
    v2=ROOT/'docs/reports/assets/ta_briefing_v2_2026-12-01_evidence.json'
    evidence=r.read_json(v2)
    preserved={str(p.relative_to(ROOT)):r.sha256(p) for p in [
        ROOT/'output/pdf/fx_ta_briefing_v2_2026-12-01.pdf',
        ROOT/'docs/reports/ta_briefing_v2_2026-12-01.md',
        ROOT/'docs/reports/ta_briefing_v2_2026-12-01.tex',v2,base.PDF,base.MD,base.EVIDENCE]}
    for name,digest in evidence['figures'].items():assert r.sha256(ROOT/name)==digest,name
    benchmark=r.ASSETS/'ta_briefing_v2_2026-12-01_benchmark.png'
    training=r.ASSETS/'ta_briefing_v2_2026-12-01_training.png'
    summary=r.pd.read_csv(r.BUNDLE/'summary.csv')
    scores=summary.loc[summary.seed.eq(-1)].set_index(['group','horizon','credit','model'])
    intervals=r.pd.read_csv(r.BUNDLE/'conditional_intervals.csv')
    uncertainty=[]
    for h,m in [(1,'nn_embedding'),(3,'nn_shared'),(12,'nn_shared')]:
        row=intervals.loc[intervals.model.eq(m)&intervals.horizon.eq(h)&intervals.credit
                          &intervals.group.eq('all')&intervals.reference.eq('random_walk')].iloc[0]
        uncertainty.append([f'{h}m',r.MODELS[m].replace(' neural net',''),
                            r.error_display(scores.loc[('all',h,True,m),r.RATIO]),
                            f'[{100*row.low:+.2f}, {100*row.high:+.2f}]'])
    pages=[
        ('01 / PROGRESS · 2 MIN','What changed this week',
         'We completed the comparison and investigated whether the apparent gains are broad.',[
            r.metric_strip(('39','Currencies: 16 advanced and 23 emerging/developing',r.GRAY),
                           ('6','Forecast settings: 1/3/12 months, credit off/on',r.TEAL)),
            r.table(['Existing foundation','Completed 30 Nov–1 Dec'],[
                ['Dataset and dated input rules','Audited sample masks and lag rules; ran matched monthly forecasts from January 2010.'],
                ['Three proposed neural designs','Fitted shared, embedding and individual networks plus five benchmark procedures.'],
                ['Policy and clustering proposals','Isolated policy/interactions; tested group fits, noise and lookbacks; investigated concentrated gains.'],
            ],[1.5,3.5]),
            r.subhead('What the labels mean'),
            r.table(['Design / comparison','Meaning'],[
                ['Shared','One network learns a common rule from all currency rows.'],
                ['Embedding','One common network also learns two identifying values per currency.'],
                ['Individual','A separate network learns from each currency\'s own history.'],
                ['Credit on / off','Add or remove USD credit stock and annual growth, lagged two quarters. The original brief requires this check.'],
            ],[1.5,3.5]),
            r.callout('The main question is whether these models lower forecast error versus keeping today\'s exchange rate unchanged. Sharing weights does not mean jointly using all currencies\' histories; that neural experiment remains unrun.'),
            base.note('Targets are 1-, 3- and 12-month LCU/USD log changes; positive means depreciation. Tuning ends before 2010; later fits use mature outcomes and past-window preprocessing. Revised histories make this a historical simulation.'),
        ]),
        ('02 / MAIN RESULT · 3 MIN','The linear benchmark is hard to beat',
         'No change has the lowest observed full-panel error. Elastic net is below every neural design in all six settings.',[
            r.figure(benchmark,'Gray: elastic net. Colored: lowest observed neural error in each setting, shown for comparison only. Bars above zero have higher error than no change.',245),
            r.callout('How to read: divide each currency\'s model RMSE by its no-change RMSE, average the ratios equally, then report the percentage difference from one. +5% means 5% more error.'),
            r.table(['Credit on','Best network','Extra RMSE','Paired 95% interval (pp)'],uncertainty,[1,1.4,1.2,2]),
            base.p('The one- and three-month intervals cross zero. These are conditional, unadjusted block intervals, not formal proof that all neural models are worse. Neither economy group has a neural average below no change.'),
            base.note('Credit is one predefined input check, not the central objective or a causal claim. At twelve months it lowers shared extra error from 7.2% to 3.6%, but raises embedding error from 5.9% to 16.1%.'),
            base.note('Samples match within each horizon. Last origins: July 2026 (1m), May 2026 (3m), August 2025 (12m). Differences across horizons also reflect these different endpoints.'),
        ]),
        ('03 / DIAGNOSTICS · 3 MIN','What the diagnostics tell us',
         'Training diagnostics and currency-level checks limit how far we can generalize.',[
            r.figure(training,'Saved twelve-month, credit-off individual-network calibration; all three seeds. Left: penalized training objective. Right: unpenalized validation MSE. Compare trends, not the numerical gap.',205),
            r.table(['Evidence','Interpretation'],[
                ['Training loss falls; best validation epochs are 1, 3 and 1.','The median fixed budget is one epoch. Early stopping is supported in this validation period; adequacy for later periods is not established.'],
                ['Same inputs and eight hidden units; different parameter sharing.','Individual models have fewer observations per weight set. Equal hidden width does not equal matched capacity.'],
                ['Separate clustering screen: only 9–12/39 currencies improve with the 18-month lookback.','Small average RMSE gains coexist with worse MAE and reverse when Argentina\'s score is omitted. This is scoring sensitivity, not removal from training.'],
            ],[2,3]),
            r.callout('A defensible conclusion: these compact configurations have not established a broad forecasting gain. This does not show that all neural networks or joint-currency models fail.'),
            base.note('The clustering screen uses three-month targets and absolute mean currency RMSE on different evaluation blocks. Do not rank its scores against the normalized neural results. Noise checks are component checks, not a full-pipeline robustness guarantee.'),
        ]),
        ('04 / DECISION · 2 MIN','What we conclude and do next',
         'Keep the current results fixed; answer the training question before expanding the architecture search.',[
            r.metric_strip(('5/39','Currencies improved by the three-month shared network with credit',r.TEAL),
                           ('+2.4%','Average normalized error versus no change for that model',r.ORANGE)),
            base.p('That model\'s small pooled error gain (−0.7%) becomes a loss (+1.7%) when Argentina\'s score is omitted. The forecasts are unchanged. Broad currency improvement and a favorable pooled score are different claims.'),
            r.subhead('One immediate research priority'),
            r.table(['Next step','Deliverable / rule','Status'],[
                ['Training-only diagnostic','Tiny-sample learning check and bounded capacity/learning-rate checks; choose rules before running. Keep the published forecasts fixed.','Pending'],
                ['Inspect results together','One notebook loads saved results and reproduces the benchmark and learning-curve plots without retraining.','Pending'],
                ['Then decide on joint forecasts','Specify one all-currency versus grouped neural comparison with matched information and a fixed evaluation plan.','Unrun'],
            ],[1.4,3.2,1]),
            r.callout('Meeting decision: agree the bounded training-only diagnostic and what would justify a joint-currency experiment next. A negative forecasting result is a valid project outcome.'),
            base.note('Remaining limits: incomplete dated policy/intervention coverage, missing real-time vintages and previously inspected evaluation periods. Correct-sign rates need a training-only directional benchmark; they do not establish trading profitability.'),
            base.note('Use the separate seven-page Version 2 only for questions about full benchmark tables, stopping budgets, seed ranges, parameter counts, formulas and the TA feedback response.'),
        ]),
    ]
    NOTES.write_text('''# Ten-minute delivery plan

1 December 2026. Four pages, with the seven-page version kept as backup.

| Page | Time | Message to say |
| --- | --- | --- |
| 1 | 0:00–2:00 | We completed the monthly neural comparison and investigated the policy/clustering candidates. Explain shared, embedding and individual in one sentence each. |
| 2 | 2:00–5:00 | Read the bar chart once: positive is worse. No change has lowest observed error; elastic net is below every neural design. Small losses at short horizons are uncertain. Credit is a required input comparison, with mixed results. |
| 3 | 5:00–8:00 | Training loss falls but the flagged model's validation favors early stopping. That raises a training/transfer question, not proof that the code is broken. The separate clustering screen's apparent gain is concentrated. |
| 4 | 8:00–10:00 | State the next training-only diagnostic briefly, then use the remaining time for the TA's decision and questions. Keep joint forecasting as a subsequent question. |

Do not present every row aloud. Use the plots and one finding per page. Keep architecture equations, full benchmark tables and detailed robustness methods in the [seven-page backup](ta_briefing_v2_2026-12-01.md).
''')
    tex,log=base.helper('ta_briefing_latex').write(pages,ROOT,PDF,MD,PREFIX)
    with MD.open('a') as stream:stream.write('\n[Ten-minute delivery plan](ta_10min_2026-12-01_notes.md) · [Detailed backup](ta_briefing_v2_2026-12-01.md).\n')
    rendered_dir=ROOT/'tmp/pdfs'/PREFIX;rendered_dir.mkdir(parents=True,exist_ok=True)
    doc=r.pdfium.PdfDocument(str(PDF));assert len(doc)==4
    rendered=[]
    for i,(_,title,_,_) in enumerate(pages):
        page=doc[i];textpage=page.get_textpage();text=' '.join(textpage.get_text_range().split())
        assert title in text and f'{i+1} / 4' in text
        bitmap=page.render(scale=1.65);path=rendered_dir/f'page-{i+1:02d}.png';bitmap.to_pil().save(path)
        bitmap.close();textpage.close();page.close();rendered.append(path)
    doc.close()
    for name,digest in preserved.items():assert r.sha256(ROOT/name)==digest,name
    for path in [MD,NOTES]:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in target:assert (path.parent/target).exists(),target
    record={'created_at_utc':datetime.now(timezone.utc).isoformat(),'pdf_pages':4,'minutes_by_page':[2,3,3,2],
            'pdf_sha256':r.sha256(PDF),'markdown_sha256':r.sha256(MD),'latex_sha256':r.sha256(tex),
            'speaker_notes_sha256':r.sha256(NOTES),'builder_sha256':r.sha256(Path(__file__)),
            'source_reports_preserved':preserved,'models_refitted':False,
            'figures':{str(p.relative_to(ROOT)):r.sha256(p) for p in [benchmark,training]},
            'rendered_pages':{str(p.relative_to(ROOT)):r.sha256(p) for p in rendered}}
    (r.ASSETS/f'{PREFIX}_evidence.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'Created four-page ten-minute version: {PDF}')


if __name__=='__main__':main()
