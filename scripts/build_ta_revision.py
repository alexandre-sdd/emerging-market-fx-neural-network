"""Build a separate TA-reviewed version without modifying the earlier report."""
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
PREFIX='ta_briefing_v2_2026-12-01'
PDF=ROOT/'output/pdf'/f'fx_{PREFIX}.pdf'
MD=ROOT/'docs/reports'/f'{PREFIX}.md'
FEEDBACK=ROOT/'docs/reports/ta_feedback_response_2026-12-01.md'
EVIDENCE=ROOT/'docs/reports/assets'/f'{PREFIX}_evidence.json'
RENDERED=ROOT/'tmp/pdfs'/PREFIX


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def feedback():
    rows=[
        ('Progress since the meeting','Separate existing foundations from completed 30 Nov–1 Dec work; do not invent the previous meeting agenda.','1','Addressed'),
        ('Neural versus linear benchmark','Add Seaborn bars comparing elastic net with the best observed neural result; show every required benchmark.','2','Addressed'),
        ('Training adequacy','Plot all three saved seed histories for the flagged twelve-month, credit-off individual model.','3','Saved diagnostics added; no refits'),
        ('Early stopping and boundary choices','Show all six fixed epoch budgets and audit first/maximum-epoch selections.','3','Addressed'),
        ('Seed sensitivity','Distinguish individual seed scores from the primary prediction ensemble.','3','Addressed; three seeds remain limited'),
        ('Capacity and fair comparison','Show per-network and full-roster parameter counts plus calibration sample sizes.','3','Addressed; capacity is not matched'),
        ('Target and forecast timing','Define LCU/USD log-change targets, depreciation sign, month-end convention and horizon-specific endpoints.','1','Addressed'),
        ('Metric clarity','Use mean currency RMSE for the feature screen and mean normalized RMSE for the neural run; explain R-squared in the reference.','2, 5, 7','Addressed'),
        ('Observed rank versus significance','Use lowest observed error; add primary paired intervals; retain conditional and selection limitations.','2, 4','Addressed'),
        ('Role of clustering','State early that shared weights do not constitute joint-currency inputs or outputs.','1, 5','Clarified; joint experiment remains unrun'),
        ('Credit emphasis','Retain the original-brief rationale and distinguish input ablation from a causal credit effect.','4','Addressed'),
        ('Direction accuracy','Keep correct-sign accuracy separate from error size; identify the missing training-only directional comparator.','6','Limitation explicit; comparator not yet tested'),
        ('Presentation density','Open with progress; concentrate the deep-learning evidence on two pages; keep equations as reference.','1–7','Addressed'),
        ('Next experimental priority','Prioritize a bounded training-only optimization/capacity diagnostic before choosing a joint-model test.','6','Planned, not presented as completed'),
        ('Interactive results notebook','Distinguish the existing reproducible scripts from a missing dedicated analysis notebook.','6','Notebook remains to be built'),
    ]
    lines=['# TA feedback: response table','',
           '1 December 2026. The separate version 2 report incorporates the review. This table distinguishes documentary fixes and recovered diagnostics from new experiments that remain pending.','',
           '| TA comment | Revision or response | V2 page | Status |','| --- | --- | --- | --- |']
    lines += ['| '+' | '.join(row)+' |' for row in rows]
    lines += ['', '[Separate revised report](ta_briefing_v2_2026-12-01.md). The earlier briefing, forecasts and model settings are preserved.','']
    FEEDBACK.write_text('\n'.join(lines))


def revised_pages(base,scores,intervals,calibration,figures,old):
    r=base.report;p=base.p;note=base.note;ratio=r.RATIO
    coverage=r.pd.read_csv(r.BUNDLE/'coverage.csv')
    support=[]
    for h in r.HORIZONS:
        local=coverage.loc[coverage.horizon.eq(h)]
        row=scores.loc[('all',h,True,'random_walk')]
        support.append([f'{h} month'+('s' if h>1 else ''),str(local.origin.nunique()),
                        f'{int(row.n):,}',str(local.origin.max())])
    bench=[]
    for m in r.MODELS:
        bench.append([{'nn_shared':'Shared','nn_embedding':'Embedding','nn_individual':'Individual'}.get(m,r.MODELS[m])]+
                     [r.error_display(scores.loc[('all',h,c,m),ratio]) for h,c in r.CASES])
    ci=[]
    for h in r.HORIZONS:
        model,row=r.winner(scores,'all',h,True,r.NEURAL)
        interval=intervals.loc[intervals.group.eq('all') & intervals.horizon.eq(h)
                              & intervals.credit & intervals.model.eq(model)
                              & intervals.reference.eq('random_walk')].iloc[0]
        ci.append([f'{h}m',r.MODELS[model].replace(' neural net',''),r.error_display(row[ratio]),
                   f'[{100*interval.low:+.2f}, {100*interval.high:+.2f}]'])
    budget=[]
    records=[]
    for h,c in r.CASES:
        case=calibration[h,c]
        budget.append([f'{h}m / '+('on' if c else 'off'),*[str(case['epochs'][m]) for m in ['shared','embedding','individual']],
                       f"{case['training_rows']:,} / {case['training_currencies']}"])
        records += [a for a in case['records'] if a['model'].startswith('nn_')]
    first=sum(a['best_epoch']==1 for a in records);last=sum(a['best_epoch']==80 for a in records)
    assert len(records)==54
    seeds=r.pd.read_csv(r.BUNDLE/'seed_variation.csv')
    shared_seed=seeds.loc[seeds.group.eq('all') & seeds.horizon.eq(3) & seeds.credit & seeds.model.eq('nn_shared')].iloc[0]
    pages=[
        ('01 / PROGRESS UPDATE · VERSION 2','Progress: what is now complete',
         'Existing foundations, completed work and the remaining deep-learning question.',[
            r.table(['Existing foundation','Completed 30 Nov–1 Dec','Current decision'],[
                ['39-currency dataset and dated input rules','Pinned and audited inputs; matched monthly evaluation at 1, 3 and 12 months.','Use existing histories; real-time vintages remain unavailable.'],
                ['Feature, policy and clustering proposals','Isolated policy/interaction tests; common-feature group fits; noise, lookback and concentration checks.','No broad advantage established; keep the primary nine-month correlation lookback.'],
                ['Shared, embedding and individual network designs','Executed three networks and five controls in six horizon/credit settings.','No change has lowest observed full-panel error; elastic net is below every network.'],
                ['Synchronized multi-currency loader','Clarified the distinction from scalar row-wise training.','Joint-currency neural comparison remains unrun.'],
            ],[1.5,2.4,2]),
            r.subhead('What is predicted?'),
            ('math',r'y^{(h)}_{i,t}=100\log\!\left(\frac{S_{i,t+h}}{S_{i,t}}\right),\qquad h\in\{1,3,12\}'),
            p('S is local currency per USD. A positive target means local-currency depreciation. No change forecasts zero. The research forecast is made at month end, with fixed macro-reference lags and credit lagged two quarters.'),
            p('Inputs are trailing FX changes (1, 3 and 12 months), twelve-month volatility, the REER gap, rate/inflation gaps versus the US and the broad USD index. Credit on adds stock and growth. With four availability flags, networks receive 12 input channels without credit or 14 with it; embeddings add two learned values.'),
            r.table(['Horizon','Monthly origins','Rows per model','Last forecast origin'],support,[1.2,1,1.2,1.5]),
            note('All horizons start January 2010; last outcomes use the August 2026 snapshot. Samples match within a horizon and between credit modes, not across horizons. All 39 currencies eventually enter; each retained currency needs at least 36 mature training rows.'),
            r.callout('Shared and embedding networks share weights across currency rows; individual networks do not. None receives all currencies\' histories jointly. A joint-currency or cluster-conditioned neural model is a separate, still-open experiment.'),
        ]),
        ('02 / DEEP-LEARNING COMPARISON','Elastic net has lower observed error',
         'In all six settings, the regularized linear model is below every compact neural network on the primary score.',[
            r.figure(figures['benchmark'],'Gray bars: elastic net. Colored bars: the lowest observed neural error, selected only for display. No architecture is selected for deployment from these rankings.',195),
            note('All values below are extra RMSE versus no change: 100 × (mean currency model/RW RMSE ratio − 1). Zero is the same error; positive is worse. This is a descriptive ranking, not a formal claim of statistical inferiority. AR is direct by horizon; the Taylor proxy lacks an output gap.'),
            r.table(['Model','1m off','1m on','3m off','3m on','12m off','12m on'],bench,[1.95,1,1,1,1,1,1]),
            r.subhead('Primary uncertainty: best observed network, credit on'),
            r.table(['Horizon','Network','Extra RMSE','Paired 95% interval (pp)'],ci,[.8,1.2,1.1,2]),
            note('Intervals resample 12-month calendar blocks, conditional on saved fits. They are not adjusted for choosing the displayed best network or multiple comparisons. One-/three-month intervals cross zero; do not describe all neural losses as statistically established.'),
            p('No neural average score is below no change in either economy group. Emerging/developing elastic net at three months has a small −0.17% point estimate, with an interval crossing zero. The 54 neural group summaries are correlated, not 54 independent experiments.'),
        ]),
        ('03 / TRAINING DIAGNOSTICS','Early stopping needs interpretation',
         'Recovered from saved pre-2010 calibration histories; no forecasts were refitted.',[
            r.figure(figures['training'],'Flagged case: twelve-month individual networks, credit off; all three seeds. Markers show each seed\'s best validation epoch. Training loss includes L2; validation MSE does not. Training is logged before the update, validation after it; compare trends, not gap sizes.',175),
            p('Individual-network training objectives fall, while validation favors epochs 1, 3 and 1. Their median fixes the later training budget at one epoch. This supports early stopping on that validation period; it does not by itself prove an optimization bug or adequate capacity for later periods.'),
            r.table(['Setting','Shared epochs','Embed. epochs','Indiv. epochs','Calib. train rows / currencies'],budget,[1.3,1,1,1,1.7]),
            note(f'Boundary audit: {first}/54 seed calibrations select epoch 1; {last}/54 select the maximum 80. Validation targets end during 2008–2009. These are calibration diagnostics, not independent performance tests.'),
            r.table(['Architecture','Parameters off / on','What is shared'],[
                ['Shared','113 / 129','One weight set across currency rows.'],
                ['Embedding','207 / 223','Common weights plus two learned values per currency.'],
                ['Individual','113 / 129 per currency','No neural weights shared: 4,407 / 5,031 over the full roster.'],
            ],[1.15,1.55,2.8]),
            note('Identical inputs and hidden width do not match capacity or data per weight set. Counts refer to full-roster storage. Twelve-month calibration has 2,331 rows across 36 currencies, with overlapping outcomes and common shocks. Epoch selection uses currency-balanced MSE, not the headline RMSE-ratio metric.'),
            note(f"Seed sensitivity: at three months with credit, standalone shared-net extra error ranges from {100*(shared_seed.min_ratio-1):.1f}% to {100*(shared_seed.max_ratio-1):.1f}%; the primary prediction ensemble is {100*(scores.loc[('all',3,True,'nn_shared'),ratio]-1):.1f}%. Averaging predictions is not best-seed selection. Three seeds are a limited sensitivity check."),
        ]),
    ]
    credit=old[3]
    pages.append(('04 / CREDIT ABLATION','Credit effects depend on the model',credit[2],credit[3]))
    cluster=old[4]
    pages.append(('05 / CLUSTERING SCREEN','Longer lookbacks do not give a broad gain',
                  'Separate three-month forecast screen: 9m and 18m refer to the correlation lookback, not the forecast horizon.',
                  [*cluster[3],note('This screen uses the mean of currency-specific RMSEs, in log-percentage-point units, on 4,172 observations in three blocks from 2017. Its absolute RMSEs are not comparable with the normalized percentages in the core neural run.')]))
    interpretation=old[5]
    keep=interpretation[3][:4]
    pages.append(('06 / INTERPRETATION AND NEXT TEST','Broad gains remain unconfirmed',interpretation[2],[
        *keep,
        r.callout('Direction check: twelve-month elastic net with credit gets 60.9% of signs right but has 1.8% more average error than no change. A training-only historical-sign comparator has not yet been evaluated; 50% alone is not an adequate reference.'),
        r.subhead('One immediate priority: training-only diagnostics'),
        r.table(['Next deliverable','Evaluation rule','Status'],[
            ['Tiny-sample and bounded capacity/budget checks','Use training/validation outcomes only; predefine loss tolerance and settings. Keep the published forecast comparison fixed.','Pending'],
            ['Decision on joint-currency modeling','After training checks, specify one all-currency versus grouped model with matched information and a fixed evaluation plan.','Unrun'],
            ['Inspectable results notebook','Load saved forecasts and reproduce benchmark, training and currency-level plots; no implicit retraining.','Pending'],
        ],[1.6,2.8,1]),
        note('Saved histories provide convergence evidence, not a complete tiny-batch or learning-rate/capacity audit. If a joint model is pursued, previously inspected historical periods remain development evidence. Release-time policy coverage and genuinely new outcomes are still needed for stronger confirmation.'),
    ]))
    guide=old[6]
    pages.append(('07 / REFERENCE GUIDE',guide[1],guide[2],guide[3]))
    return pages,{'epoch_one_choices':first,'epoch_maximum_choices':last,'seed_calibrations':54}


def main():
    base=module('build_ta_briefing');r=base.report
    _,_,validation,calibration,_=r.checked_inputs()
    prior=r.read_json(base.EVIDENCE)
    preserved_names=[base.PDF,base.MD,base.MD.with_suffix('.tex'),base.EVIDENCE,
                     ROOT/'scripts/build_ta_briefing.py',ROOT/'scripts/ta_briefing_latex.py',
                     ROOT/'scripts/ta_briefing_visuals.py',r.PDF,r.MD,r.ASSETS/f'{r.PREFIX}_evidence.json']
    preserved={str(p.relative_to(ROOT)):r.sha256(p) for p in preserved_names}
    for name,digest in prior['figures'].items():assert r.sha256(ROOT/name)==digest,name
    weekly_path=r.ASSETS/'weekly_review_2026-12-01.json'
    assert r.sha256(weekly_path)==prior['weekly_review_sha256']
    base.WEEKLY.update(r.read_json(weekly_path))
    base.FIGURES.update({
        'results_best_networks':r.ASSETS/'ta_briefing_2026-12-01_best_network_bars.png',
        'results_architectures':r.ASSETS/'ta_briefing_2026-12-01_architecture_bars.png',
        'results_credit_intervals':r.ASSETS/'ta_briefing_2026-12-01_credit_intervals_sns.png',
        'currencies':r.ASSETS/'ta_briefing_2026-12-01_currencies_sns.png',
        'weekly_screen':r.ASSETS/'ta_briefing_2026-12-01_weekly_concentration.png',
    })
    summary=r.pd.read_csv(r.BUNDLE/'summary.csv')
    scores=summary.loc[summary.seed.eq(-1)].set_index(['group','horizon','credit','model']).sort_index()
    intervals=r.pd.read_csv(r.BUNDLE/'conditional_intervals.csv')
    old=base.pages(scores,intervals,r.pd.read_csv(r.BUNDLE/'currency_metrics.csv'),validation)
    visual=module('ta_revision_visuals')
    figures={'benchmark':visual.benchmark(scores,r.ASSETS,PREFIX,r.RATIO),
             'training':visual.learning_curves(calibration,r.ASSETS,PREFIX)}
    content,boundary=revised_pages(base,scores,intervals,calibration,figures,old)
    assert len(content)==7
    feedback()
    tex,log=base.helper('ta_briefing_latex').write(content,ROOT,PDF,MD,PREFIX)
    with MD.open('a') as stream:stream.write('\n[TA feedback response table](ta_feedback_response_2026-12-01.md).\n')
    RENDERED.mkdir(parents=True,exist_ok=True)
    doc=r.pdfium.PdfDocument(str(PDF));assert len(doc)==7
    renders=[]
    for index,(_,title,_,_) in enumerate(content):
        page=doc[index];textpage=page.get_textpage()
        text=' '.join(textpage.get_text_range().split())
        assert title in text and f'{index+1} / 7' in text,(index,title)
        bitmap=page.render(scale=1.65);path=RENDERED/f'page-{index+1:02d}.png'
        bitmap.to_pil().save(path);bitmap.close();textpage.close();page.close();renders.append(path)
    doc.close()
    for name,digest in preserved.items():assert r.sha256(ROOT/name)==digest,name
    for p in [MD,FEEDBACK]:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' not in target:assert (p.parent/target.split('#')[0]).exists(),target
    evidence={'created_at_utc':datetime.now(timezone.utc).isoformat(),'pdf_pages':7,
              'pdf_sha256':r.sha256(PDF),'markdown_sha256':r.sha256(MD),'latex_sha256':r.sha256(tex),
              'feedback_table_sha256':r.sha256(FEEDBACK),'builder_sha256':r.sha256(Path(__file__)),
              'visuals_sha256':r.sha256(ROOT/'scripts/ta_revision_visuals.py'),
              'parent_report_preserved':preserved,'fit_manifest_sha256':r.sha256(r.BUNDLE/'manifest.json'),
              'analysis_manifest_sha256':r.sha256(r.BUNDLE/'analysis_manifest.json'),
              'calibration_sha256':{f'h{h}_credit{int(c)}':r.sha256(r.BUNDLE/f'h{h}_credit{int(c)}'/'calibration.json') for h,c in r.CASES},
              'boundary_audit':boundary,'models_refitted':False,'plots':'Seaborn','typesetting':'pdfLaTeX',
              'latex_log_sha256':r.sha256(log),'figures':{str(p.relative_to(ROOT)):r.sha256(p) for p in figures.values()},
              'rendered_pages':{str(p.relative_to(ROOT)):r.sha256(p) for p in renders}}
    EVIDENCE.write_text(json.dumps(evidence,indent=2)+'\n')
    print(f'Created separate seven-page revision: {PDF}')


if __name__=='__main__':main()
