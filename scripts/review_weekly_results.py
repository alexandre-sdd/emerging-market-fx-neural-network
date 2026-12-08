"""Reconcile this week's saved experiments without refitting models."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/reports/assets/weekly_review_2026-12-01.json'


def read(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run():
    names=['literature_screen_2026-11-30','clustering_iteration_2026-11-30',
           'forecast_diagnostics_2026-11-30','neural_project_2026-12-01']
    checks={}
    for name in names:
        bundle=ROOT/'reports/forecasting'/name
        manifest=json.loads((bundle/'manifest.json').read_text())
        for filename,digest in manifest['outputs'].items():
            assert sha(bundle/filename)==digest,(name,filename)
        source_count=0
        for section in ['source_sha256','implementation_sha256','source_and_fit_sha256','analysis_implementation_sha256']:
            for filename,digest in manifest.get(section,{}).items():
                assert sha(ROOT/filename)==digest,(name,filename)
                source_count+=1
        checks[name]={'manifest_sha256':sha(bundle/'manifest.json'),
                      'verified_outputs':len(manifest['outputs']),'verified_source_records':source_count}
    core=ROOT/'reports/forecasting/neural_project_2026-12-01'
    analysis=json.loads((core/'analysis_manifest.json').read_text())
    for name,digest in analysis['outputs'].items():assert sha(core/name)==digest,name
    case_count=0
    for path in core.glob('h*_credit*/complete.json'):
        for name,digest in json.loads(path.read_text())['outputs'].items():
            assert sha(path.parent/name)==digest,name
            case_count+=1
    checks['neural_case_outputs']=case_count
    checks['neural_analysis_outputs']=len(analysis['outputs'])
    cells=defaultdict(list)
    for row in read(core/'currency_metrics.csv'):
        if row['seed']=='-1':cells[(row['model'],int(row['horizon']),row['credit']=='True')].append(row)
    summaries={}
    all_groups=[]
    for row in read(core/'summary.csv'):
        if row['seed']!='-1':continue
        if row['model'].startswith('nn_'):all_groups.append(row)
        if row['group']!='all':continue
        key=row['model'],int(row['horizon']),row['credit']=='True'
        local=cells[key]
        assert len(local)==39
        ratios=[float(r['rmse_ratio_vs_rw']) for r in local]
        for r in local:
            assert math.isclose(float(r['r2_vs_rw_pct']),100*(1-float(r['mse'])/float(r['rw_mse'])),abs_tol=1e-9)
        ratio=statistics.mean(ratios)
        r2=statistics.mean(100*(1-r*r) for r in ratios)
        wins=sum(r<1 for r in ratios)
        assert math.isclose(ratio,float(row['mean_currency_rmse_ratio_vs_rw']),abs_tol=1e-10)
        assert math.isclose(r2,float(row['mean_currency_r2_vs_rw_pct']),abs_tol=1e-8)
        assert wins==int(row['n_currencies_beating_rw'])
        assert sum(int(r['n']) for r in local)==int(row['n'])
        summaries['|'.join(map(str,key))]={'extra_error_pct':100*(ratio-1),'mean_oos_r2_pct':r2,
                                          'currency_wins':wins,'rows':int(row['n'])}
    assert len(summaries)==48
    assert len(all_groups)==54 and all(float(r['mean_currency_rmse_ratio_vs_rw'])>=1 for r in all_groups)
    diag=ROOT/'reports/forecasting/forecast_diagnostics_2026-11-30'
    agg={r['model']:r for r in read(diag/'aggregate.csv')}
    curr=read(diag/'currency.csv')
    omissions={r['model']:float(r['rmse_difference_vs_reference'])
               for r in read(diag/'leave_one_currency_out.csv') if r['omitted_currency']=='ARS'}
    mean=float(agg['currency_mean']['rmse'])
    comparison=[]
    for model,label in [('currency_mean','Historical mean'),('J_cluster_pooled_selection','9m grouped'),
                        ('J_grouped18_fixed9selection','18m sensitivity'),('L_grouped18_reselected','18m reselected'),
                        ('M_grouped18_mean_blend','18m mean blend')]:
        row=agg[model]
        comparison.append({'model':model,'label':label,'rmse':float(row['rmse']),
                           'mae':float(row['mae']),'difference_vs_mean':float(row['rmse'])-mean,
                           'currency_wins_vs_mean':sum(float(r['rmse_delta'])<0 for r in curr if r['model']==model),
                           'difference_without_ars':omissions.get(model)})
    cluster=ROOT/'reports/forecasting/clustering_iteration_2026-11-30'
    paired=read(cluster/'paired_differences.csv')
    grouped=next(r for r in paired if r['model']=='J_cluster_pooled_selection' and r['reference']=='G_rfe10')
    routing=read(cluster/'routing_refit_aggregate.csv')
    policy=json.loads((ROOT/'config/currency_policy_events.json').read_text())['events']
    ledger_currencies={e['currency'] for e in policy}
    assert len(policy)==42 and len(ledger_currencies)==16
    forecast_currencies={row['currency'] for local in cells.values() for row in local}
    assert len(ledger_currencies & forecast_currencies)==14
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'period':'30 November–1 December 2026',
            'output_verification':checks,'models_refitted':False,'core_cells_recomputed':len(summaries),
            'neural_group_cells_not_beating_rw':len(all_groups),'core_results':summaries,
            'screen_comparison':comparison,'grouped_minus_pooled':{k:float(grouped[k]) for k in
            ['rmse_difference','conditional_block_low','conditional_block_high']},
            'routing_noise_rmse_range':[min(float(r['rmse']) for r in routing),max(float(r['rmse']) for r in routing)],
            'policy_records':len(policy),'policy_currencies':len(ledger_currencies),
            'policy_forecast_currencies':len(ledger_currencies & forecast_currencies),
            'context_source_sha256':{name:sha(ROOT/name) for name in [
                'notebooks/04_robust_rolling_kmeans.ipynb','notebooks/05_r2kmeans_methodology_audit.ipynb',
                'docs/data/feature_iteration_audit_2026-11-30.md','docs/data/currency_policy_audit.md',
                'docs/data/client_literature_bridge.md']},
            'incomplete_work':['IMF/debt and political features','complete intervention ledger','historical real-time vintages',
                               'joint-currency or cluster-conditioned neural comparison'],
            'scope_correction':'Grouped scalar Ridge and row-wise shared networks do not test synchronized multi-output neural forecasting.'}
    DEST.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    result=run()
    print(json.dumps({k:result[k] for k in ['output_verification','core_cells_recomputed','screen_comparison','scope_correction']},indent=2))
