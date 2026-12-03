"""Four presentation pages plus a quick network appendix."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util
import json
import re

ROOT=Path(__file__).resolve().parents[1]
PREFIX='ta_meeting_blend_2026-12-01'


def main():
    spec=importlib.util.spec_from_file_location('base',ROOT/'scripts/build_ta_briefing.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    r=base.report
    _,_,_,calibration,_=r.checked_inputs()
    neural=r.read_json(ROOT/'config/neural_project.json')['neural']
    assert neural['hidden']==8 and neural['embedding_dim']==2
    for (h,c),case in calibration.items():
        assert len(case['design']['features'])+len(case['design']['extra_channels'])==12+2*int(c)
    pdf=ROOT/'output/pdf'/f'fx_{PREFIX}.pdf'
    md=ROOT/'docs/reports'/f'{PREFIX}.md'
    notes=ROOT/'docs/reports'/f'{PREFIX}_notes.md'
    preserved={}
    for name in ['ta_10min_2026-12-01','ta_briefing_2026-12-01','ta_briefing_v2_2026-12-01']:
        for p in [ROOT/'output/pdf'/f'fx_{name}.pdf',ROOT/'docs/reports'/f'{name}.md',
                  ROOT/'docs/reports'/f'{name}.tex',r.ASSETS/f'{name}_evidence.json']:
            preserved[str(p.relative_to(ROOT))]=r.sha256(p)
    for name in ['ta_briefing_2026-12-01','ta_briefing_v2_2026-12-01']:
        for p,digest in r.read_json(r.ASSETS/f'{name}_evidence.json')['figures'].items():
            assert r.sha256(ROOT/p)==digest,p
    benchmark=r.ASSETS/'ta_briefing_v2_2026-12-01_benchmark.png'
    training=r.ASSETS/'ta_briefing_v2_2026-12-01_training.png'
    architecture=r.ASSETS/'ta_briefing_2026-12-01_architecture_bars.png'
    tiles=r.ASSETS/'ta_briefing_2026-12-01_currencies_sns.png'
    summary=r.pd.read_csv(r.BUNDLE/'summary.csv')
    scores=summary.loc[summary.seed.eq(-1)].set_index(['group','horizon','credit','model']).sort_index()
    short={'nn_shared':'Shared','nn_embedding':'Embedding','nn_individual':'Individual'}
    credit_rows=[[short[m],r.error_display(scores.loc[('all',12,False,m),r.RATIO]),
                  r.error_display(scores.loc[('all',12,True,m),r.RATIO])] for m in r.NEURAL]
    group_rows=[]
    for group,label in [('advanced','Advanced (16)'),('emerging_and_developing','Emerging/developing (23)')]:
        group_rows.append([label]+[r.error_display(r.winner(scores,group,h,True,r.NEURAL)[1][r.RATIO]) for h in r.HORIZONS])
    pages=[
        ('01 / PROGRESS AND RESULT · 2 MIN','What changed and what we found',
         'Completed monthly forecasts, architecture comparisons and robustness checks on 39 currencies.',[
            r.metric_strip(('6/6','Core settings with lowest observed error from no change',r.GRAY),
                           ('0/3','Neural designs lowering full-panel average error in any setting',r.ORANGE)),
            r.table(['Existing foundation','Completed this week'],[
                ['39-currency panel and dated rules','Audited inputs and sample masks; ran matched monthly forecasts from January 2010.'],
                ['Neural and clustering proposals','Compared three neural designs with five controls; tested policy additions, grouping, windows and noise.'],
            ],[1.5,3.5]),
            r.figure(benchmark,'Gray: elastic net. Colored: the lowest observed neural error in each setting, selected for display only. Elastic net is below every neural design in all six settings.',200),
            r.callout('Positive bars mean more error than no change. Compute each currency\'s model/RW RMSE ratio, average equally, then report the percentage difference from one. +5% means 5% more error.'),
            base.note('The observed ranking is not proof that all networks are statistically worse. Credit-on best-network paired 95% intervals (percentage points) are [−0.18, +3.53] at 1m, [−0.01, +4.68] at 3m and [+0.11, +8.77] at 12m. These are conditional and not selection-adjusted.'),
            base.note('39 currencies: 16 advanced, 23 emerging/developing. Targets are LCU/USD log changes; positive means depreciation. Core inputs are past FX changes/volatility, REER, rate/inflation gaps and a broad USD index, plus credit when on. Tuning ends before 2010; revised histories limit real-time validity.'),
        ]),
        ('02 / ARCHITECTURES AND CREDIT · 3 MIN','Separate networks usually have more error',
         'Individual networks have the highest observed neural error in five of six settings.',[
            r.figure(architecture,'Network colors stay fixed. Hatched bars: credit off; solid bars: credit on. All values are extra RMSE versus no change.',235),
            base.p('**Shared:** one common rule across currency rows. **Embedding:** a common rule plus two learned values identifying each currency. **Individual:** a separate model per currency. All use eight tanh hidden units and average three seeded forecasts.'),
            r.subhead('Credit changes the ranking, not the main conclusion'),
            base.p('The original brief requires the on/off check. On adds USD credit stock and annual growth, lagged two quarters, to test information about dollar financing conditions. It is an input comparison, not a causal credit effect.'),
            r.table(['12-month network','Credit off','Credit on'],credit_rows,[1.6,1,1]),
            r.subhead('No neural average beats no change in either group'),
            r.table(['Best network, credit on','1 month','3 months','12 months'],group_rows,[2.2,1,1,1]),
            base.note('Small exception among linear models: emerging/developing elastic net at 3m has −0.17% average extra error, with an interval crossing zero. Horizon samples end July 2026 (1m), May 2026 (3m) and August 2025 (12m); they match within each horizon.'),
        ]),
        ('03 / BREADTH AND TRAINING · 3 MIN','A pooled gain can hide broad losses',
         'Three-month shared network with credit: only 5 of 39 currencies improve versus their own no-change forecast.',[
            r.figure(tiles,'Teal: lower RMSE than no change. Orange: equal or higher RMSE. One tile per currency.',115),
            r.metric_strip(('+2.4%','Mean relative error; currencies count equally',r.ORANGE),
                           ('−0.7%','Pooled error; volatile currencies have more influence',r.TEAL)),
            base.p('Omitting Argentina\'s score changes pooled error to **+1.7%**. Argentina stays in the primary comparison; this changes scoring only, with no refitting.'),
            r.figure(training,'Saved 12m, credit-off individual-network calibration; all three seeds. Training loss includes L2; validation MSE does not. Compare trends, not gap sizes.',170),
            base.p('Training objectives fall, but best validation epochs are 1, 3 and 1; their median fixes the later budget at one epoch. This supports early stopping on that validation period, without establishing adequate capacity or training for later periods. Equal hidden width does not match parameter counts or observations per weight set.'),
            base.note('A separate three-month clustering screen shows the same concentration concern: 18-month correlation lookbacks improve only 9–12/39 currencies, raise MAE and lose their mean RMSE advantage when Argentina\'s score is omitted. Its sample and absolute-error metric differ from the neural run.'),
        ]),
        ('04 / INTERPRETATION AND DECISION · 2 MIN','What we conclude and do next',
         'A valid negative result, a bounded next experiment and a clear status update.',[
            r.callout('These compact models have not established a broad forecasting advantage. Shared weights pool currency observations; they do not jointly use all currencies\' histories. The joint-currency neural question remains open.'),
            r.subhead('One immediate priority'),
            r.table(['Next step','Deliverable / rule','Status'],[
                ['Training-only diagnostic','Tiny-sample learning and bounded capacity/learning-rate checks. Fix the rules first and preserve the current forecast comparison.','Pending'],
                ['Inspect results together','A notebook loads saved forecasts and reproduces the plots without implicit retraining.','Pending'],
                ['Then decide on joint forecasts','One predefined all-currency versus grouped neural comparison, using matched information and a fixed evaluation plan.','Unrun'],
            ],[1.5,3.2,1]),
            r.subhead('Professor\'s follow-ups'),
            r.table(['Workstream','Current status'],[
                ['Correlations / noise','Nine-month primary lookback, 6/12/18-month checks, routing noise and limited selector refits completed. These are component checks.'],
                ['Exogenous policies','Reused 42 selected public records across 16 currencies, including 14 in the forecast roster. Coverage is incomplete.'],
                ['Still open','Intervention/independent-vs-Fed moves, IMF/debt and political features, real-time vintages and the joint-currency neural comparison.'],
            ],[1.4,3.6]),
            r.callout('Meeting decision: agree the training-only diagnostic and the evidence needed to justify a joint-currency experiment next. Previously inspected months remain development evidence.'),
            base.note('Keep the seven-page TA-reviewed version as backup for full benchmark tables, uncertainty methods, stopping budgets, seed ranges, parameter counts and equations. Directional accuracy needs its own training-only comparator; forecast errors do not establish trading profitability.'),
        ]),
        ('APPENDIX / QUICK NETWORK GUIDE','The three networks, in plain language',
         'Reference for questions; the ten-minute presentation remains pages 1–4.',[
            base.p('A neural network learns a rule that turns economic inputs into one predicted exchange-rate change. Our three designs differ in how they share that rule across currencies.'),
            r.table(['Network','How it learns','Currency identity'],[
                ['Shared','One network learns from all currencies together. The same rule is applied to every currency.','It receives economic inputs without a currency-name tag.'],
                ['Embedding','One common network also learns two numbers identifying each currency. It can share patterns and treat currencies differently.','The learned currency tag is added to the economic inputs. These numbers are learned, not manually assigned economic labels.'],
                ['Individual','Each currency has its own network, trained on its own rows. EUR and JPY, for example, have separate neural weights.','The currency determines which separate network is used.'],
            ],[1,2.5,2]),
            r.subhead('A concrete example'),
            base.p('Imagine EUR and JPY had exactly the same economic inputs. The **shared** network would give the same forecast. The **embedding** network could give different forecasts because their currency tags differ. The **individual** networks could differ because they learned separate rules.'),
            r.subhead('Depth and width: the exact architecture'),
            base.p('**Depth:** one hidden layer. **Width (breadth):** eight neurons in that layer. Each network has two dense transformations: inputs to hidden units, then hidden units to one output. The embedding lookup adds inputs, not a second hidden layer.'),
            r.table(['Network','Inputs: credit off / on','Hidden layer','Output'],[
                ['Shared','12 / 14','1 layer × 8 neurons','1 predicted change'],
                ['Embedding','14 / 16, including 2 learned currency values','1 layer × 8 neurons','1 predicted change'],
                ['Individual','12 / 14 per network','1 layer × 8 neurons per network','1 per currency; 39 separate networks'],
            ],[1,1.9,1.5,1.8]),
            ('math',r'\text{inputs}\ \longrightarrow\ 8\text{ tanh hidden units}\ \longrightarrow\ 1\text{ linear forecast}'),
            base.note('The 12 base channels are eight economic inputs plus four availability/carry flags. Credit adds two channels. Embedding adds two more identifying values. Hidden activation is tanh; the output is linear. Each horizon/credit case averages three seeded fits; 39 separate models or three seeds do not make a network deeper.'),
            r.subhead('And what does 6/6 mean?'),
            r.callout('There are three networks, but six forecasting settings: 1-, 3- and 12-month horizons, each with credit off or on. **6/6 means no change had the lowest observed average error in every setting.** It does not refer to the embedding model.'),
            base.p('The embedding model was the best neural model in three settings, while still having more average error than no change in all six. For example, at one month with credit, setting no-change error to 100 gives embedding error of about 101.8.'),
        ]),
    ]
    notes.write_text('''# Mixed briefing: ten-minute delivery plan

| Page | Time | Focus |
| --- | --- | --- |
| 1 | 0:00–2:00 | What was completed; read positive bars as extra error. No change has lowest observed error, and elastic net is below all networks. |
| 2 | 2:00–5:00 | Explain the three designs in one sentence each. Show the fixed colors and credit comparison, then the group result. |
| 3 | 5:00–8:00 | Only five currencies improve; pooled scoring changes the story. Use the learning curves to explain the early-stopping question. |
| 4 | 8:00–10:00 | State the next training-only diagnostic, summarize professor follow-ups and use the remaining time for the TA's decision/questions. |

Page 5 is an optional network appendix, outside the ten-minute plan. Do not read every table cell aloud. Use the [seven-page TA-reviewed version](ta_briefing_v2_2026-12-01.md) for detailed questions. Both source reports remain unchanged.
''')
    tex,log=base.helper('ta_briefing_latex').write(pages,ROOT,pdf,md,PREFIX)
    with md.open('a') as stream:stream.write('\n[Timed delivery notes](ta_meeting_blend_2026-12-01_notes.md) · [Detailed backup](ta_briefing_v2_2026-12-01.md).\n')
    target=ROOT/'tmp/pdfs'/PREFIX;target.mkdir(parents=True,exist_ok=True)
    doc=r.pdfium.PdfDocument(str(pdf));assert len(doc)==5
    renders=[]
    for i,(_,title,_,_) in enumerate(pages):
        page=doc[i];tp=page.get_textpage();text=' '.join(tp.get_text_range().split())
        assert title in text and f'{i+1} / 5' in text
        bitmap=page.render(scale=1.65);path=target/f'page-{i+1:02d}.png';bitmap.to_pil().save(path)
        bitmap.close();tp.close();page.close();renders.append(path)
    doc.close()
    for name,digest in preserved.items():assert r.sha256(ROOT/name)==digest,name
    for path in [md,notes]:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link:assert (path.parent/link).exists(),link
    record={'created_at_utc':datetime.now(timezone.utc).isoformat(),'pdf_pages':5,'presentation_pages':4,'appendix_pages':1,'minutes_by_page':[2,3,3,2,0],
            'pdf_sha256':r.sha256(pdf),'markdown_sha256':r.sha256(md),'latex_sha256':r.sha256(tex),
            'speaker_notes_sha256':r.sha256(notes),'builder_sha256':r.sha256(Path(__file__)),
            'source_reports_preserved':preserved,'models_refitted':False,
            'figures':{str(p.relative_to(ROOT)):r.sha256(p) for p in [benchmark,training,architecture,tiles]},
            'rendered_pages':{str(p.relative_to(ROOT)):r.sha256(p) for p in renders}}
    (r.ASSETS/f'{PREFIX}_evidence.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'Created four presentation pages plus network appendix: {pdf}')


if __name__=='__main__':main()
