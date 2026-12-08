"""Read-only figures and concise LaTeX report for the deeper-network experiment."""
from pathlib import Path
import sys,json,hashlib,importlib.util
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import ta_briefing_latex as latex

BUNDLE=ROOT/'reports/forecasting/deep_neural_2026-12-01'
ASSETS=ROOT/'docs/reports/assets'
PREFIX='deep_neural_2026-12-01'
RATIO='mean_currency_rmse_ratio_vs_rw'
ARCH=['shared','embedding','individual']
COLORS=['#245B91','#087F7A','#A94B22']

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def block(kind,value):return kind,value
def table(head,rows):return 'table',(head,rows,[1.6]+[1.]*(len(head)-1))
def fig(p,caption,height):return 'figure',(p,caption,height)

def main():
    manifest=read(BUNDLE/'manifest.json')
    for name,digest in manifest['outputs'].items():assert sha(BUNDLE/name)==digest
    for name,digest in manifest['source_sha256'].items():assert sha(ROOT/name)==digest
    for name,digest in manifest['case_manifests'].items():assert sha(ROOT/name)==digest
    raw=pd.read_csv(BUNDLE/'summary.csv');s=raw.loc[raw.seed.eq(-1)].set_index(['group','horizon','credit','model']).sort_index()
    intervals=pd.read_csv(BUNDLE/'conditional_intervals.csv')
    sns.set_theme(style='whitegrid',font_scale=.92,rc={'axes.spines.top':False,'axes.spines.right':False})
    ASSETS.mkdir(parents=True,exist_ok=True)
    figure,axes=plt.subplots(3,2,figsize=(10,7),sharex=True,sharey=True)
    for row,h in enumerate([1,3,12]):
        for col,c in enumerate([False,True]):
            ax=axes[row,col]
            data=[]
            for a in ARCH:
                for family,label in [('nn_','8 units'),('nn_wide_','16 units'),('nn_deep_','Deeper')]:
                    data.append({'Architecture':a.title(),'Version':label,'Extra error (%)':100*(s.loc[('all',h,c,family+a),RATIO]-1)})
            sns.barplot(data=pd.DataFrame(data),x='Architecture',y='Extra error (%)',hue='Version',
                        order=[a.title() for a in ARCH],hue_order=['8 units','16 units','Deeper'],
                        palette=['white']*3,errorbar=None,ax=ax)
            for k,container in enumerate(ax.containers):
                for j,bar in enumerate(container):
                    bar.set_facecolor(COLORS[j]);bar.set_edgecolor(COLORS[j]);bar.set_alpha([.25,.55,1.][k]);bar.set_hatch(['//','..',''][k])
            en=100*(s.loc[('all',h,c,'elastic_net'),RATIO]-1)
            ax.axhline(en,color='#4C616F',linestyle='--',linewidth=1)
            ax.axhline(0,color='#193747',linewidth=1)
            ax.set_title(f'{h} month'+('s' if h!=1 else '')+f' | Credit {"on" if c else "off"}',loc='left',weight='bold')
            ax.set_xlabel('');ax.set_ylabel('Extra RMSE (%)' if col==0 else '');ax.legend_.remove()
            ax.tick_params(axis='x',labelbottom=True)
    figure.legend(handles=[Patch(facecolor='#4C616F',alpha=a,hatch=h,label=l) for a,h,l in
                           [(.25,'//','Original: 8'),(.55,'..','Wider: 16'),(1.,'','Selected deeper')]],
                  loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01))
    figure.tight_layout(rect=[0,0,1,.96]);bars=ASSETS/f'{PREFIX}_bars.png';figure.savefig(bars,dpi=240);plt.close(figure)
    # Comparable unpenalized training and validation MSE for one prespecified diagnostic case.
    cal=read(BUNDLE/'h12_credit0/calibration.json');figure,axes=plt.subplots(1,3,figsize=(10,2.55),sharey=True)
    for ax,layers in zip(axes,[[16],[16,8],[16,8,4]]):
        trial=next(t for t in cal['trials'] if t['architecture']=='individual' and t['hidden_layers']==layers)
        for record in trial['seed_records']:
            hist=pd.DataFrame(record['history'])
            ax.plot(hist.epoch,hist.train_mse,color='#245B91',alpha=.65)
            ax.plot(hist.epoch,hist.validation_mse,color='#A94B22',alpha=.65,linestyle='--')
            best=record['best_epoch'];v=hist.loc[hist.epoch.eq(best),'validation_mse'].iloc[0]
            ax.scatter([best],[v],color='#A94B22',s=14)
        ax.set_title(' → '.join(map(str,layers))+f' | budget {trial["epochs"]}',loc='left')
        ax.set_xlabel('Epoch');ax.set_ylabel('Standardized MSE' if ax is axes[0] else '')
    figure.tight_layout();training=ASSETS/f'{PREFIX}_training.png';figure.savefig(training,dpi=240);plt.close(figure)
    counts={};rows=[];selection=[];group_rows=[];paired=[]
    for h in [1,3,12]:
        for c in [False,True]:
            label=f'{h}m / {"on" if c else "off"}'
            values=[s.loc[('all',h,c,'nn_deep_'+a),RATIO] for a in ARCH]
            rows.append([label]+[f'{100*(v-1):+.2f}%' for v in values]+[f'{100*(s.loc[("all",h,c,"elastic_net"),RATIO]-1):+.2f}%'])
            record=read(BUNDLE/f'h{h}_credit{int(c)}/calibration.json')
            selection.append([label]+[' → '.join(map(str,record['plans']['nn_deep_'+a]['hidden_layers']))+f" / {record['plans']['nn_deep_'+a]['epochs']} ep" for a in ARCH])
            for a in ARCH:
                v=s.loc[('all',h,c,'nn_deep_'+a),RATIO]
                counts.setdefault('below_rw',0);counts['below_rw']+=int(v<1)
                for ref,key in [('nn_'+a,'improves_old'),('nn_wide_'+a,'improves_wide'),('elastic_net','improves_enet')]:
                    counts.setdefault(key,0);counts[key]+=int(v<s.loc[('all',h,c,ref),RATIO])
            for group,short in [('advanced','Advanced'),('emerging_and_developing','EMDE')]:
                values=[s.loc[(group,h,c,'nn_deep_'+a),RATIO] for a in ARCH]
                group_rows.append([label,short]+[f'{100*(v-1):+.2f}%' for v in values])
            # Shared is reported consistently, never selected on evaluation performance.
            ci=intervals.loc[intervals.group.eq('all') & intervals.horizon.eq(h) & intervals.credit.eq(c) & intervals.model.eq('nn_deep_shared') & intervals.reference.eq('nn_shared')].iloc[0]
            paired.append([label,f'{100*ci.difference:+.2f}',f'[{100*ci.low:+.2f}, {100*ci.high:+.2f}]'])
    all_deep=s.reset_index().query("group == 'all' and model.str.startswith('nn_deep_')",engine='python')
    all_deep['extra']=100*(all_deep[RATIO]-1)
    best=all_deep.loc[all_deep.extra.idxmin()];worst=all_deep.loc[all_deep.extra.idxmax()]
    # Evidence report stays factual regardless of the sign of the results.
    result=f"Deeper models beat no change in {counts['below_rw']}/18 full-panel comparisons. They improve on their matching eight-unit model in {counts['improves_old']}/18 and on the 16-unit control in {counts['improves_wide']}/18."
    comparison=[]
    for a in ARCH:
        subset=intervals.loc[intervals.group.eq('all') & intervals.model.eq('nn_deep_'+a)]
        old=subset.loc[subset.reference.eq('nn_'+a)]
        wide=subset.loc[subset.reference.eq('nn_wide_'+a)]
        comparison.append([a.title(),f'{int(old.difference.lt(0).sum())}/6',f'{int(wide.difference.lt(0).sum())}/6',f'{int(old.high.lt(0).sum())}/6'])
    seed_scores=raw.loc[raw.seed.ge(0) & raw.group.eq('all') & raw.model.eq('nn_deep_shared') & raw.horizon.eq(1) & raw.credit.eq(True),RATIO]
    seed_low,seed_high=100*(seed_scores.min()-1),100*(seed_scores.max()-1)
    pages=[
      ('01 / DEEPER NETWORK RESULTS','Depth helps individual networks',
       'But none of the 18 deeper-model averages beats the no-change forecast.',[
        block('callout','Individual networks improve on both the original and wider controls in all six settings. Shared and embedding gains are mixed. Extra depth has not established a forecasting advantage over no change or elastic net.'),
        fig(bars,'Blue: shared; teal: embedding; orange: individual. Faint/hatched: original 8 or wider 16 units; solid: selected deeper layout. Zero = no change. Dashed gray = elastic net. Lower bars are better.',330),
        block('paragraph','Each bar is the mean of currency-level model/RW RMSE ratios, expressed as extra error. +5% means 5% more error than no change. This is not R-squared. The comparison uses identical targets and forecast dates within each horizon.'),
        block('note',result+' Eighteen comparisons = three designs × three horizons × two credit settings. These are observed rankings, not independent statistical tests.'),
      ]),
      ('02 / WHAT WAS FIT','More layers, same information',
       'Only depth and width change; each setting still averages three independently seeded forecasts.',[
        table(['Design','Original','Width control','Depth candidates'],[
          ['Shared / individual','8 → 1','16 → 1','16 → 8 → 1; 16 → 8 → 4 → 1'],
          ['Embedding','Same layers + tag','Same layers + tag','Same layers + two learned currency values'],
        ]),
        block('paragraph','Shared uses one common network. Embedding adds a two-number currency tag to that common network. Individual fits separate weights per currency. All hidden layers use tanh; the output is linear. These remain row-wise models, not a joint forecast using the histories of every currency at once.'),
        block('math',r'\mathbf h_1=\tanh(W_1\mathbf z+\mathbf b_1),\quad \mathbf h_2=\tanh(W_2\mathbf h_1+\mathbf b_2),\quad \widehat y=\mathbf w_3^{\mathsf T}\mathbf h_2+b_3'),
        block('note','Here z is 12 input channels without credit, or 14 with credit. The embedding model adds two channels. Credit is USD credit stock and annual growth, lagged two quarters. It tests dollar financing information, as required by the project brief.'),
        block('subhead','Selected hidden widths / fixed epoch budget'),
        table(['Horizon / credit','Shared','Embedding','Individual'],selection),
        block('paragraph','Training targets end by December 2007. Validation starts January 2008, with target endpoints no later than December 2009. For each candidate, the median best epoch across three seeds fixes its budget. Refitting at that budget determines validation score; the lower-scoring deep candidate is kept. The 16-unit control is always retained.'),
        block('callout','Yes: validation governs the individual networks too. They share one selected layout and epoch budget per horizon/credit setting, selected across supported currencies; weights are fitted separately. This is not 39 independently tuned validation searches.'),
        block('note','Monthly expanding refits use only matured targets; preprocessing is fitted anew on training rows. Adam 0.01, L2 0.001, clip 5, max 80 epochs, patience 10. Shared, credit-off parameter counts: 113 (8), 225 (16), 353 (16 → 8), 385 (16 → 8 → 4). This does not fully isolate depth from capacity.'),
      ]),
      ('03 / NUMBERS AND LIMITS','What the comparison supports',
       'Equal currency weighting prevents the most volatile currencies from dominating the headline.',[
        table(['Horizon / credit','Deep shared','Deep embedding','Deep individual','Elastic net'],rows),
        block('note','All entries: extra RMSE versus no change. Negative is better. Models were selected before the deeper-model forecasts were evaluated, using the previously specified validation rule.'),
        table(['Design','Lower than original','Lower than wider','95% interval below 0 vs original'],comparison),
        block('note','Each count is out of six horizon/credit settings. The last column counts paired intervals wholly favoring depth. Intervals use 300 paired 12-month calendar-block draws, resampling currencies together. Conditional on fitted forecasts and selection; no multiple-comparison adjustment.'),
        block('callout',f"Depth beats pooled elastic net in {counts['improves_enet']}/18 full-panel comparisons. A lower bar than the original network establishes an observed improvement for that comparison; it does not establish a useful or statistically reliable forecasting advantage."),
        block('paragraph','This is a historical development follow-up: the post-2010 period had already been inspected. Revised historical inputs also prevent a real-time performance claim. Keep the original experiment as the baseline and do not choose more layers, epochs or features from these evaluation results.'),
        block('note','39 currencies (16 advanced, 23 EMDE). Same original policy exclusions. Each procedure: 7,715 scored rows at 1m; 7,633 at 3m; 7,260 at 12m. Latest origins: July 2026, May 2026 and August 2025 respectively. Group, currency, pooled-error and seed results are saved with the full evidence bundle.'),
      ]),
      ('04 / TRAINING AND GROUP CHECKS','Validation still matters with depth',
       'A bounded capacity test, not a search until a positive result appears.',[
        fig(training,'12-month, credit-off individual-network calibration, all three seeds. Blue: training MSE; dashed orange: validation MSE; dots: best validation epochs. Both exclude L2 and use the same target scaling.',145),
        table(['Horizon / credit','Group','Deep shared','Deep embedding','Deep individual'],group_rows),
        block('note','Group results use each group\'s own equal-currency mean. EMDE means emerging and developing currencies. At 12m with credit, the deep individual model has 4.4% lower pooled error, but 5.4% higher equal-currency error and improves only 6/39 currencies. The pooled gain is not a broad gain.'),
        block('callout',f'Initialization matters: one-month shared model with credit has extra error of {seed_low:+.1f}% to {seed_high:+.1f}% across individual seeds. The three-seed ensemble is +14.4%. One-epoch budgets leave substantial initialization sensitivity; these results do not isolate overfitting from undertraining.'),
        block('note','Next: define a training-only budget/stability check before another historical comparison. Keep the simple benchmarks. A future or otherwise uninspected holdout is needed for independent validation; direction and portfolio claims need their own tests.'),
      ]),
    ]
    pdf=ROOT/'output/pdf'/f'fx_{PREFIX}.pdf';md=ROOT/'docs/reports'/f'{PREFIX}.md'
    latex.write(pages,ROOT,pdf,md,PREFIX)
    text=md.read_text();text=text[:text.rfind('\n---\n')]
    md.write_text(text+'\n\nReproduce: `scripts/run_deep_neural.py --calibrate-all`, six `--case H:C` runs, `--summarize`, then `scripts/build_deep_neural_report.py`. Configuration: `config/deep_neural.json`. Evidence: `reports/forecasting/deep_neural_2026-12-01/manifest.json`.\n')
    evidence={'fit_manifest_sha256':sha(BUNDLE/'manifest.json'),'counts':counts,'figures':{str(p.relative_to(ROOT)):sha(p) for p in [bars,training]},'pdf_sha256':sha(pdf)}
    (ASSETS/f'{PREFIX}_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(result);print(pdf)

if __name__=='__main__':main()
