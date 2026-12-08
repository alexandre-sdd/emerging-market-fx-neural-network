"""Build a two-page FX update from supplied reports and frozen forecast scores.

No models are fitted. Source numbers are checked before typesetting.
"""
from pathlib import Path
import hashlib,json,re,subprocess,shutil,sys
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pypdf import PdfReader
import pypdfium2 as pdfium

PREFIX='fx_client_update_2026-12-02'
ASSETS=ROOT/'docs/reports/assets'
OUT=ROOT/'output/pdf'/f'{PREFIX}.pdf'
DOC=ROOT/'docs/reports/client_update_2026-12-02'
BUILD=ROOT/'tmp/latex'/PREFIX
RENDER=ROOT/'tmp/pdfs'/PREFIX
RATIO='mean_currency_rmse_ratio_vs_rw'

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):return json.loads(path.read_text())

class PolicyTable(HTMLParser):
    """Read the reported numbers from HTML rather than duplicate plot constants."""
    def __init__(self):
        super().__init__();self.depth=0;self.rows=[];self.row=[];self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='table':self.depth+=1
        elif self.depth and tag=='tr':self.row=[]
        elif self.depth and tag in ['th','td']:self.cell=[]
    def handle_data(self,data):
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag=='table':self.depth-=1
        elif self.depth and tag in ['th','td']:
            self.row.append(' '.join(''.join(self.cell).split()));self.cell=None
        elif self.depth and tag=='tr':self.rows.append(self.row)

def monetary_visuals(policy_text,scores,forecasts):
    parser=PolicyTable();parser.feed(policy_text)
    labels={'Which party is in power':'Party control','Political uncertainty':'Political uncertainty',
            'Fed policy vs a Taylor rule':'Fed / Taylor gap','Follows the Fed or independent':'Fed-following'}
    policy=[]
    for row in parser.rows:
        if row[0] in labels:
            policy.append({'feature':row[0],'label':labels[row[0]],'period':'2010–2026',
                           'r2_change_points':float(row[1].replace('−','-'))})
            if row[0]=='Fed policy vs a Taylor rule':
                assert '2004–2009' in row[2]
                earlier=float(re.search(r'([−+-]?\d+\.\d+)',row[2]).group(1).replace('−','-'))
    assert len(policy)==4 and {r['feature'] for r in policy}==set(labels)
    policy.append({'feature':'Fed earlier-period check','label':'Fed gap: 2004–09','period':'2004–2009','r2_change_points':earlier})
    credit=[]
    for architecture in ['shared','embedding','individual']:
        model='nn_deep_'+architecture
        for h in [1,3,12]:
            f=forecasts.loc[forecasts.model.eq(model)&forecasts.horizon.eq(h)]
            off=f.loc[~f.credit].set_index(['origin','currency'])[['actual']].sort_index()
            on=f.loc[f.credit].set_index(['origin','currency'])[['actual']].sort_index()
            pd.testing.assert_frame_equal(off,on)
            without=float(scores.loc[('all',h,False,model),RATIO]);with_=float(scores.loc[('all',h,True,model),RATIO])
            credit.append({'model':model,'horizon':h,'rmse_ratio_without':without,'rmse_ratio_with':with_,
                           'reduction_pp':100*(without-with_),'matched_rows':len(off),
                           'first_origin':off.index.get_level_values('origin').min(),
                           'last_origin':off.index.get_level_values('origin').max()})
    expected_ends={1:'2026-07',3:'2026-05',12:'2025-08'}
    assert all(r['first_origin']=='2010-01' and r['last_origin']==expected_ends[r['horizon']] for r in credit)
    policy_path=ASSETS/f'{PREFIX}_policy_numbers.csv';credit_path=ASSETS/f'{PREFIX}_credit_numbers.csv'
    pd.DataFrame(policy).to_csv(policy_path,index=False);pd.DataFrame(credit).to_csv(credit_path,index=False)
    from matplotlib import font_manager
    for p in (Path(matplotlib.get_data_path())/'fonts/ttf').glob('DejaVuSans*.ttf'):font_manager.fontManager.addfont(str(p))
    sns.set_theme(style='white',font='DejaVu Sans')
    fig,(left,right)=plt.subplots(1,2,figsize=(9.6,2.7),gridspec_kw={'width_ratios':[1.2,1]})
    y=[0,1,2,3,4.7];gains=[r['r2_change_points'] for r in policy]
    bars=left.barh(y,gains,height=.62,color='#A94B22')
    bars[-1].set_facecolor('white');bars[-1].set_edgecolor('#A94B22');bars[-1].set_hatch('///')
    left.axhline(3.85,color='#CBD5D9',linewidth=.8,linestyle='--');left.axvline(0,color='#627885',linewidth=.8)
    for position,value in zip(y,gains):
        left.text(value+(.14 if value>=0 else -.14),position,f'{value:+.1f}',ha='left' if value>=0 else 'right',va='center',fontsize=11.8,weight='bold')
    left.set_yticks(y,labels=[r['label'] for r in policy],fontsize=11.3)
    left.set_xlim(-3.8,4.2);left.set_ylim(5.3,-.6);left.set_xticks([-3,0,3]);left.tick_params(axis='x',labelsize=10.8)
    left.set_title('FED / POLITICS\nR² change (points)',fontsize=13,color='#A94B22',weight='bold',pad=12)
    sns.despine(ax=left,left=True,bottom=True)
    values=np.array([r['reduction_pp'] for r in credit]).reshape(3,3)
    sns.heatmap(values,annot=np.array([[f'{v:+.1f}' for v in row] for row in values]),fmt='',
                cmap=sns.diverging_palette(25,220,s=70,l=55,as_cmap=True),center=0,vmin=-14,vmax=14,
                linewidths=2,linecolor='white',cbar=False,annot_kws={'size':12.8,'weight':'bold'},
                xticklabels=['1m','3m','12m'],yticklabels=['Shared','Embedding','Individual'],ax=right)
    right.tick_params(axis='both',length=0,labelsize=11.3);right.tick_params(axis='y',rotation=0)
    right.set_title('USD CREDIT\nError reduction (pp)',fontsize=13,color='#245B91',weight='bold',pad=12)
    fig.subplots_adjust(left=.205,right=.995,top=.74,bottom=.13,wspace=.70)
    visual=ASSETS/f'{PREFIX}_monetary_visuals.png';fig.savefig(visual,dpi=280,bbox_inches='tight',pad_inches=.04);plt.close(fig)
    return visual,policy_path,credit_path,policy,credit
def verify_bundle(path):
    manifest=read(path/'manifest.json')
    for name,digest in manifest['outputs'].items():assert sha(path/name)==digest,name
    hashes=manifest.get('source_and_fit_sha256',manifest.get('source_sha256',{}))
    for name,digest in hashes.items():assert sha(ROOT/name)==digest,name
    return pd.read_csv(path/'summary.csv')

def main():
    ASSETS.mkdir(exist_ok=True);BUILD.mkdir(parents=True,exist_ok=True);RENDER.mkdir(parents=True,exist_ok=True)
    inputs=read(ASSETS/'client_update_2026-12-02_inputs.json')
    source=ROOT/inputs['source'];reader=PdfReader(source);text=reader.pages[0].extract_text()
    models=['ridge','nn8','deep','xgboost'];countries=[r['currency'] for r in inputs['rows']]
    # Verify each of the 80 manually transcribed numbers against its source row.
    source_rows={}
    for row in inputs['rows']:
        match=re.search(r'\('+row['currency']+r'\*?\)\s+((?:[+-]\d+\.\d+\s*){8})',text)
        assert match,row['currency']
        numbers=[float(n) for n in re.findall(r'[+-]\d+\.\d+',match.group(1))]
        expected=[row['scores'][m][stage] for m in models for stage in ['validation','test']]
        np.testing.assert_allclose(numbers,expected,atol=1e-12,rtol=0)
        source_rows[row['currency']]=numbers
    qualifiers={r['currency'] for r in inputs['rows'] if any(s['validation']>.03 and s['test']>.03 for s in r['scores'].values())}
    assert len(qualifiers)==9 and 'EUR' not in qualifiers
    neural_qualifiers={r['currency'] for r in inputs['rows'] if any(r['scores'][m]['validation']>.03 and r['scores'][m]['test']>.03 for m in ['nn8','deep'])}
    assert neural_qualifiers==qualifiers
    alternatives=inputs['alternative_rows']
    assert len(alternatives)==1 and alternatives[0]['currency']=='JPY'
    for row in alternatives:
        matches=list(re.finditer(r'\('+row['currency']+r'\*?\)\s+((?:[+-]\d+\.\d+\s*){8})',text))
        assert len(matches)==2
        numbers=[float(n) for n in re.findall(r'[+-]\d+\.\d+',matches[-1].group(1))]
        expected=[row['scores'][m][stage] for m in models for stage in ['validation','test']]
        np.testing.assert_allclose(numbers,expected,atol=1e-12,rtol=0)
    table_rows=inputs['rows']+alternatives
    assert len(table_rows)==11 and len({r['currency'] for r in table_rows})==10
    # Entire supplied PDFs are read; latest politics figures checked literally.
    previous=ROOT/'docs/reports/others/fx_forecasting_progress_2026-11-11 (1).pdf'
    prior_text='\n'.join(p.extract_text() for p in PdfReader(previous).pages)
    assert '-0.061' in prior_text and 'eight' in prior_text.lower()
    politics=ROOT/'docs/reports/others/FX_politics_synthesis.html'
    policy_text=politics.read_text()
    for token in ['+3.2','−1.2','34 currencies, 3 months','2004–2009']:assert token in policy_text
    assert '2004–2009 had never been used to evaluate any model.' in policy_text
    oldpath=ROOT/'reports/forecasting/neural_project_2026-12-01'
    newpath=ROOT/'reports/forecasting/deep_neural_2026-12-01'
    old=verify_bundle(oldpath);new=verify_bundle(newpath)
    panel=pd.read_parquet(oldpath/'inputs.parquet')
    calibration=read(oldpath/'h1_credit0/calibration.json')
    credit_calibration=read(oldpath/'h1_credit1/calibration.json')
    assert len(panel)==15288 and panel.index.get_level_values('currency').nunique()==39
    assert str(panel.index.get_level_values('period').min())=='1994-01' and str(panel.index.get_level_values('period').max())=='2026-08'
    assert calibration['training_rows']==2772 and calibration['validation_rows']==851
    assert len(calibration['design']['features'])+len(calibration['design']['extra_channels'])==12
    assert len(credit_calibration['design']['features'])+len(credit_calibration['design']['extra_channels'])==14
    split_check=ASSETS/f'{PREFIX}_split_check.json'
    assert read(split_check)['horizon_and_gap_months']==3
    scores=new.loc[new.seed.eq(-1)].set_index(['group','horizon','credit','model']).sort_index()
    deep=new.loc[new.seed.eq(-1)&new.group.eq('all')&new.model.str.startswith('nn_deep_')]
    assert len(deep)==18 and (deep[RATIO]>1).all()
    assert all(row[RATIO]>scores.loc[('all',row.horizon,row.credit,'elastic_net'),RATIO] for _,row in deep.iterrows())
    assert all(scores.loc[('all',h,c,'nn_deep_individual'),RATIO]<scores.loc[('all',h,c,'nn_individual'),RATIO] for h in [1,3,12] for c in [False,True])
    assert all(scores.loc[('all',h,c,'nn_deep_individual'),RATIO]<scores.loc[('all',h,c,'nn_wide_individual'),RATIO] for h in [1,3,12] for c in [False,True])
    monetary,policy_path,credit_path,policy_data,credit_data=monetary_visuals(policy_text,scores,pd.read_parquet(newpath/'primary_predictions.parquet'))
    # Reuse the embedded upper chart itself: no redrawing, resampling or recoloring.
    chart_key='/FormXob.41e037bfced46f232876c8aa6dfc10ee'
    source_page=reader.pages[1]
    assert chart_key.encode() in source_page.get_contents().get_data()
    original=next(image for image in source_page.images if image.name.startswith(chart_key[1:]+'.'))
    chart=ASSETS/f'{PREFIX}_original_start_month.png'
    chart.write_bytes(original.data)
    with Image.open(chart) as image:
        assert image.size==original.image.size==(2440,460)
        assert image.convert('RGB').tobytes()==original.image.convert('RGB').tobytes()
    # Preserve all source validation/test values and group structure in a compact table.
    names={'AUD':'Australia (AUD)','KRW':'South Korea (KRW)','NZD':'New Zealand (NZD)',
           'BAM':r'Bosnia-Herz. (BAM)','EUR':r'Euro area (EUR)$^\dagger$','MKD':'N. Macedonia (MKD)',
           'RON':'Romania (RON*)','RSD':'Serbia (RSD*)','CNY':'China (CNY)','JPY':'Japan (JPY)'}
    table=[r'{\fontsize{9}{11}\selectfont\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}',
           r'\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{.25\linewidth}*{8}{>{\centering\arraybackslash}X}@{}}',
           r'\rowcolor{pale} & \multicolumn{2}{c}{\textbf{Ridge}} & \multicolumn{2}{c}{\textbf{NN: 8}} & \multicolumn{2}{c}{\textbf{NN: 16--8--4}} & \multicolumn{2}{c}{\textbf{XGBoost}}\\',
           r'\rowcolor{pale}\textbf{Currency} & Val & Test & Val & Test & Val & Test & Val & Test\\[2pt]\hline']
    for i,row in enumerate(table_rows):
        if i in [0,3,8,10]:
            label={0:'Group 0 (3 shown / 14 currencies)',3:'Group 1 (5 shown / 14 currencies)',8:'Group 2 / RFECV list (2 shown / 11 currencies)',10:'Group 2 / alternative table list (Japan repeated)'}[i]
            table.append(r'\rowcolor{pale}\multicolumn{9}{l}{\textbf{'+label+r'}}\\')
        cells=[names[row['currency']]]
        for m in models:
            s=row['scores'][m];qualified=s['validation']>.03 and s['test']>.03
            exception=row['currency']=='EUR' and m=='deep'
            if exception:assert s['validation']==.026 and s['test']==.037
            for stage in ['validation','test']:
                cells.append((r'\cellcolor{good}' if qualified or exception else '')+f'{s[stage]:+.3f}')
        table.append(' & '.join(cells)+r'\\')
    table.append(r'\end{tabularx}\par}')
    results_table='\n'.join(table)
    tex=r'''\RequirePackage{fix-cm}
\documentclass[10pt,letterpaper]{article}
\usepackage[margin=0.62in,top=0.52in,bottom=0.58in,footskip=20pt]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}
\usepackage[table]{xcolor}
\usepackage{graphicx,tabularx,array,amsmath,tcolorbox,fancyhdr,hyperref,enumitem}
\usepackage[T1]{sansmath}\sansmath
\SetSymbolFont{largesymbols}{sans}{OMX}{lmex}{m}{n}
\definecolor{ink}{HTML}{193747}\definecolor{teal}{HTML}{087F7A}\definecolor{muted}{HTML}{4C616F}\definecolor{pale}{HTML}{EBF3F5}
\definecolor{good}{HTML}{D6EEDC}\definecolor{blue}{HTML}{245B91}\definecolor{orange}{HTML}{A94B22}
\color{ink}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\setlength{\emergencystretch}{2em}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}\renewcommand{\footrulewidth}{0.4pt}
\fancyfoot[L]{\footnotesize\color{muted}Group COST 2 | FX forecasting | 2 December 2026}
\fancyfoot[R]{\footnotesize\color{muted}\thepage\ / 2}
\hypersetup{pdftitle={FX forecasting: December update},pdfauthor={Group COST 2},colorlinks=true,urlcolor=teal}
\newcommand{\eyebrow}[1]{{\small\bfseries\color{teal}#1}\par\vspace{3pt}}
\newcommand{\titleline}[1]{{\fontsize{22}{25}\selectfont\bfseries #1}\par\vspace{2pt}}
\newcommand{\sub}[1]{\par\vspace{3pt}{\fontsize{12}{14}\selectfont\bfseries #1}\par\vspace{-1pt}}
\newcommand{\smallnote}[1]{\par{\fontsize{8.5}{10.5}\selectfont\color{muted}#1\par}}
\setlength{\skip\footins}{6pt}
\newtcolorbox{takeaway}{colback=pale,colframe=pale,boxrule=0pt,sharp corners,left=8pt,right=8pt,top=5pt,bottom=5pt,before skip=5pt,after skip=5pt}
\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.1}
\begin{document}\fontsize{10}{12.1}\selectfont\raggedright
\eyebrow{FX FORECASTING / UPDATE SINCE 10 NOVEMBER}
\titleline{Since November: local neural gains}
\smallnote{\textbf{Data reminder:} 39 currencies; 15,288 monthly panel rows (January 1994--August 2026, before filtering). \textbf{Cluster study:} 38 candidates, 15 selected inputs; eight rolling windows (2000--2019 to 2007--2026), chronological 80/10/10 training/validation/test with three-month gaps. \textbf{Core networks:} 12/14 input channels without/with credit (+2 for embeddings); calibration training through 2007, validation in 2008--2009, expanding test from January 2010 (1m calibration: 2,772 training / 851 validation rows).}
\textbf{Nine currencies} have a neural model with validation and test $R^2>0.03$ against the training-average forecast. A broad forecasting advantage remains unproven.
\sub{What changed since the last update?}
{\fontsize{9}{11}\selectfont\renewcommand{\arraystretch}{1.08}
\begin{tabularx}{\linewidth}{@{}>{\bfseries\raggedright\arraybackslash}p{.12\linewidth} >{\raggedright\arraybackslash}p{.34\linewidth} >{\raggedright\arraybackslash}X@{}}
 & \textbf{Last update} & \textbf{Now}\\[3pt]\hline
Models & Pooled/grouped Ridge with fixed global lists; initial neural runs generalized poorly. & Cluster-specific inputs, early-stopped 8-unit and 16--8--4 networks; XGBoost tested.\\[4pt]
Evidence & Average Ridge test scores were negative; no broad forecasting gain. & Nine selected currencies meet the neural threshold; full-panel improvement remains unproven.\\[4pt]
Follow-ups & Further neural comparisons were proposed. & Separate and deeper networks tested; their equal-currency averages still exceed no change.\\
\end{tabularx}}
\smallnote{Different experiments: this comparison describes research progress, not a matched before-and-after performance gain. [1--3]}
\sub{Cluster-based results: where the gains appear}
The three-month study models three groups separately; inputs are selected on the first training period. Scores below are medians across the eight overlapping windows.
\par\vspace{3pt}\textbf{Reported country subset: validation and test $R^2$}\par
RESULTS_TABLE
\smallnote{Scores are decimal $R^2$ relative to the training-average forecast. \textbf{Green = qualifying models: validation AND test $R^2>0.03$ (3\%), not merely positive scores.} $\dagger$ EUR's deeper network is the highlighted exception (0.026 / 0.037). Countries were selected using both outcomes; Japan appears under two feature lists. * High-inflation currency. Early-stopped networks; medians are not confidence bounds.}
\textbf{Reading the result.} The 8-unit network leads the reported neural models for AUD/NZD; deeper networks show gains for several European currencies and CNY/JPY. Ridge remains stronger for KRW; no model dominates this selected screen. [2]
\begin{takeaway}\textbf{Benchmark matters.} Here, $R^2=3\%$ means 3\% lower \emph{squared error} than the training-average FX forecast. It does not establish improvement over a no-change forecast, and is not 3\% lower RMSE.\end{takeaway}
\textbf{Separate all-currency check.} Deeper individual networks improve on original and wider controls in all six horizon/credit settings. Yet \textbf{none of the 18 deeper-model averages beats no change or pooled elastic net} on mean currency-relative RMSE.
\smallnote{Each currency counts equally. No change equals the driftless random walk. Three-seed ensembles; pre-2010 selection. Revised histories and inspected evaluation months make these development results. Full-panel cluster performance and complete grouping/preprocessing timing remain unverified.}
\newpage
\eyebrow{FX FORECASTING / INPUTS, BENCHMARKS AND NEXT TEST}
\titleline{From feature patterns to forecast tests}
\sub{Which features move with unusual FX moves?}
The start-month chart compares feature anomalies in normal versus unusual three-month FX periods, using January 2000--September 2015 training data. Emerging-market equities: 4\% versus 20\%; Shanghai equities: 6\% versus 19\%.
\includegraphics[width=\linewidth]{ORIGINAL_CHART}\par
\smallnote{Training-only anomaly frequencies: 15 features selected from 64 candidates. This association does not establish publication-time availability, causality or out-of-sample forecasting skill.}
\sub{US policy and dollar credit: different predictive tests}
\textbf{What credit means:} BIS US-dollar borrowing by non-bank borrowers outside the US. We add \textbf{two inputs: log credit outstanding and annual log growth}, both lagged two quarters and shared across currencies. \textbf{Why test it:} the brief asks whether global dollar-financing conditions help predict FX changes. Fed features measure policy. Higher values indicate improvement in each panel; their units differ.
\includegraphics[width=\linewidth]{MONETARY_VISUAL}\par
\smallnote{\textbf{Policy:} $R^2$-point change versus the study's reference model (34 currencies, 3m). First four bars: 2010--2026. The hatched bar tests adding the same Fed/Taylor-gap feature in 2004--2009, a period not previously used for evaluation. \textbf{Credit:} selected deeper models\footnote{\textbf{Shared:} one network learns from currencies together. \textbf{Embedding:} that shared network also receives two learned values identifying each currency. \textbf{Individual:} each currency has its own network weights.}, $100(\mathrm{ratio}_{\mathrm{without}}-\mathrm{ratio}_{\mathrm{with}})$, where ratio is mean currency model/RW RMSE. Blue means less error with credit; orange means more. Credit covers 39 currencies from January 2010; last origins: July 2026 (1m), May 2026 (3m), August 2025 (12m). Depth/stopping selected separately before 2010: a procedure comparison, not a causal effect.}
\textbf{Decision:} the Fed gain reverses in the earlier-period check, so the extension is closed. Credit effects are mixed; a positive credit cell does not imply beating no change.
\sub{Next steps}
\begin{itemize}[leftmargin=12pt,itemsep=2pt,topsep=2pt,parsep=0pt]
\item \textbf{Training:} run more random seeds; test batch size 32 and learning rate 0.001 for the cluster models, using the existing validation set without an extra 15\% holdout.
\item \textbf{Data clarity:} record start dates, feature counts and training/validation/test sizes for each workstream.
\item \textbf{Presentation:} prepare loss curves for around five illustrative currencies and retain full-country results in an appendix.
\end{itemize}
\textbf{Conclusion:} local neural gains are promising; a broad forecasting advantage remains unproven.
\end{document}
'''
    tex=tex.replace('RESULTS_TABLE',results_table).replace('ORIGINAL_CHART',str(chart.relative_to(ROOT))).replace('MONETARY_VISUAL',str(monetary.relative_to(ROOT)))
    preamble,body=tex.split(r'\begin{document}',1)
    body=re.sub(r'\s*\[\d+(?:\s*(?:,|--|-)\s*\d+)*\]','',body)
    tex=preamble+r'\begin{document}'+body
    DOC.with_suffix('.tex').write_text(tex)
    command=['/Library/TeX/texbin/pdflatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape','-output-directory='+str(BUILD),str(DOC.with_suffix('.tex'))]
    for _ in range(2):
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stdout[-4000:])
    log=(BUILD/(DOC.name+'.log')).read_text()
    assert 'Overfull' not in log,log[log.find('Overfull')-100:log.find('Overfull')+250]
    assert 'LaTeX Font Warning' not in log and 'Missing character:' not in log
    shutil.copy2(BUILD/(DOC.name+'.pdf'),OUT)
    doc=pdfium.PdfDocument(OUT);assert len(doc)==2,f'Expected two pages, got {len(doc)}'
    for i in range(2):doc[i].render(scale=1.7).to_pil().save(RENDER/f'page-{i+1}.png')
    final_reader=PdfReader(OUT)
    extracted=[' '.join(p.extract_text().split()) for p in final_reader.pages]
    assert 'Nine currencies' in extracted[0] and '18 deeper' in extracted[0]
    assert all('2 December 2026' in t for t in extracted)
    visible=' '.join(extracted)
    metadata=json.dumps(dict(final_reader.metadata))
    assert not re.search(r'client',visible+' '+metadata,re.IGNORECASE)
    assert 'Last update' in extracted[0] and 'Now' in extracted[0]
    assert all(label in extracted[0] for label in ['Data reminder:', '15,288', '80/10/10', '2,772', '851'])
    assert 'Immediate milestone' not in visible
    assert 'Next steps' in extracted[1] and 'Conclusion:' in extracted[1]
    assert all(label in extracted[1] for label in ['Shared:', 'Embedding:', 'Individual:', 'not previously used for evaluation'])
    assert '+0.036' in extracted[0] and 'alternative table list' in extracted[0]
    assert 'US policy and dollar credit' in extracted[1]
    assert all(label in extracted[1] for label in ['non-bank borrowers outside the US', 'log credit outstanding and annual log growth', 'shared across currencies'])
    assert 'Sources:' not in visible and not re.search(r'\[\d+(?:[,-]\d+)*\]',visible)
    sources=[source,previous,politics,ROOT/'docs/reports/others/fx_clustering_results_2026-11-17.pdf',ASSETS/'client_update_2026-12-02_inputs.json',split_check,oldpath/'manifest.json',newpath/'manifest.json']
    evidence={'scope':'Two-page FX update; no new fitting; supplied teammate results attributed, not independently replayed',
              'sources_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},
              'checks':{'pdf_pages':2,'country_scores_verified':88,'country_list_rows':11,'unique_currencies_in_table':10,'source_qualifying_currencies':sorted(qualifiers),'qualifying_neural_currencies_verified':9,'all_18_deeper_means_above_rw_and_elastic_net':True,'individual_improves_original_and_wide_in_all_six':True,'latex_overfull_warnings':0,'neutral_text_and_metadata':True,'last_update_now_present':True,'editorial_milestone_removed':True,'meeting_followups_present':True,'credit_policy_distinction_present':True,'original_chart_pixels_unchanged':True,'visible_reference_block_removed':True,'html_policy_values_extracted':len(policy_data),'matched_credit_cells_verified':len(credit_data),'network_definition_footnote_present':True,'earlier_fed_check_explained':True},
              'embedded_chart':{'source':str(source.relative_to(ROOT)),'page':2,'panel':'upper: feature at the start month','xobject':chart_key,'pixels':[2440,460],'method':'Original embedded PNG extracted without resampling or redrawing'},
              'monetary_visual':{'policy_metric':'R2 point change versus policy-study reference; four 2010–2026 results and one 2004–2009 Fed check','credit_metric':'100*(mean RMSE ratio without credit minus with credit); selected deeper procedures, not causal effect'},
              'typography':{'text_family':'Helvetica / Nimbus Sans','math_style':'Sans serif with scalable math symbols','sizes_pt':{'titles':22,'section_headings':12,'body':10,'tables':9,'captions':8.5,'footnotes_and_footer':8},'font_substitution_warnings':0,'missing_glyph_warnings':0,'original_chart_preserved':True},
              'outputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [OUT,DOC.with_suffix('.tex'),chart,monetary,policy_path,credit_path]},
              'builder_sha256':sha(Path(__file__))}
    (ASSETS/f'{PREFIX}_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('VERIFIED: 2 pages; 88 source scores; unchanged original chart; distinct credit and Fed blocks.');print(OUT)

if __name__=='__main__':main()
