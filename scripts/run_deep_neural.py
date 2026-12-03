"""Frozen, resumable deeper-network follow-up on the original matched panel."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from fx_forecasting.evaluation.backtest import (CoreDesign,feature_names,balanced_weights,train_mask,score_mask,parameter_hash)
from fx_forecasting.models.deep_networks import fit_deep
from fx_forecasting.evaluation.metrics import summarize_core,clark_west_by_currency

CONFIG=ROOT/'config/deep_neural.json'
FIT_FILES=['config/deep_neural.json','scripts/run_deep_neural.py',
           'src/fx_forecasting/models/deep_networks.py','src/fx_forecasting/models/networks.py',
           'src/fx_forecasting/evaluation/backtest.py','src/fx_forecasting/evaluation/metrics.py']


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(path.read_text())


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)


def prepare(config):
    source=ROOT/config['source_bundle'];output=ROOT/config['output_bundle']
    original=read(source/'manifest.json')
    for name,digest in original['outputs'].items():assert sha(source/name)==digest,name
    for name,digest in original['source_and_fit_sha256'].items():assert sha(ROOT/name)==digest,name
    files=[*FIT_FILES,str((source/'manifest.json').relative_to(ROOT)),str((source/'inputs.parquet').relative_to(ROOT))]
    hashes={name:sha(ROOT/name) for name in files}
    fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'prepared.json').exists():
        result=read(output/'prepared.json')
        if result['fingerprint']!=fingerprint:raise ValueError('Fit inputs/code changed; use a new bundle')
        return result,source,output
    prior=read(source/'prepared.json')
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'fingerprint':fingerprint,
            'source_sha256':hashes,'currencies':prior['currencies'],'groups':prior['groups']}
    write(output/'prepared.json',result)
    return result,source,output


def calibration_data(table,horizon,credit,config,currencies):
    periods=table.index.get_level_values('period');names=table.index.get_level_values('currency')
    ids=names.map({c:i for i,c in enumerate(currencies)}).to_numpy(int)
    target=table[f'target_{horizon}m'].to_numpy(float)
    training=train_mask(table,horizon,config['initial_fit_end'],config['minimum_training_rows'])
    supported=set(names[training])
    validation=np.asarray(table.eligible_input & np.isfinite(target)
                          & (periods>=pd.Period(config['validation_start'],'M'))
                          & ((periods+horizon)<=pd.Period(config['validation_target_end'],'M'))
                          & names.isin(supported),dtype=bool)
    if not training.any() or not validation.any():raise ValueError('Empty calibration split')
    design=CoreDesign.fit(table,training,feature_names(credit),target[training],ids[training])
    return {'x':design.transform(table.loc[training]),'y':design.target(target[training]),'ids':ids[training],
            'weights':balanced_weights(ids[training]),'xv':design.transform(table.loc[validation]),
            'yv':design.target(target[validation]),'iv':ids[validation],
            'wv':balanced_weights(ids[validation]),'actual':target[validation],'design':design,
            'training_rows':int(training.sum()),'validation_rows':int(validation.sum()),
            'training_currencies':len(supported),'latest_training_endpoint':str((periods[training]+horizon).max()),
            'latest_validation_endpoint':str((periods[validation]+horizon).max())}


def settings(config,currencies,layers,seed,epochs):
    return dict(n_currencies=len(currencies),hidden_layers=tuple(layers),embedding_dim=config['embedding_dim'],
                epochs=epochs,learning_rate=config['learning_rate'],l2=config['l2'],seed=seed,
                patience=config['patience'],gradient_clip=config['gradient_clip'])


def ratio(actual,prediction,ids):
    f=pd.DataFrame({'id':ids,'square':(actual-prediction)**2,'reference':actual**2}).groupby('id').mean()
    if not f.reference.gt(0).all():raise ValueError('Zero validation reference variance')
    return float(np.sqrt(f.square/f.reference).mean())


@threadpool_limits.wrap(limits=1)
def calibrate(table,horizon,credit,config,currencies,fingerprint):
    data=calibration_data(table,horizon,credit,config,currencies)
    trials=[];plans={}
    for architecture in config['architectures']:
        candidates=[]
        for layers in [config['wide_control'],*config['deep_candidates']]:
            records=[]
            for seed in config['seeds']:
                net=fit_deep(data['x'],data['y'],data['ids'],architecture,sample_weight=data['weights'],
                             validation=(data['xv'],data['yv'],data['iv'],data['wv']),
                             **settings(config,currencies,layers,seed,config['max_epochs']))
                records.append({'seed':seed,'best_epoch':int(net.best_epoch),'history':net.history,
                                'parameter_count':net.parameter_count})
            epochs=int(np.median([r['best_epoch'] for r in records]));predictions=[]
            for seed in config['seeds']:
                net=fit_deep(data['x'],data['y'],data['ids'],architecture,sample_weight=data['weights'],
                             **settings(config,currencies,layers,seed,epochs))
                predictions.append(data['design'].inverse(net.predict(data['xv'],data['iv'])))
            score=ratio(data['actual'],np.mean(predictions,axis=0),data['iv'])
            trial={'architecture':architecture,'hidden_layers':layers,'epochs':epochs,
                   'validation_ratio':score,'seed_records':records,'parameter_count':net.parameter_count}
            trials.append(trial);candidates.append(trial)
        deep=min(candidates[1:],key=lambda a:(a['validation_ratio'],len(a['hidden_layers'])))
        for family,choice in [('deep',deep),('wide',candidates[0])]:
            plans[f'nn_{family}_{architecture}']={key:choice[key] for key in
                ['architecture','hidden_layers','epochs','validation_ratio','parameter_count']}
    return {'fingerprint':fingerprint,'horizon':horizon,'credit':credit,'plans':plans,'trials':trials,
            'training_rows':data['training_rows'],'validation_rows':data['validation_rows'],
            'training_currencies':data['training_currencies'],
            'latest_training_endpoint':data['latest_training_endpoint'],
            'latest_validation_endpoint':data['latest_validation_endpoint'],
            'design':data['design'].metadata()}


def calibrate_all(config,prepared,source,output):
    table=pd.read_parquet(source/'inputs.parquet');markers={}
    for h in config['horizons']:
        for credit in config['credit_modes']:
            case=output/f'h{h}_credit{int(credit)}';case.mkdir(exist_ok=True);path=case/'calibration.json'
            if not path.exists():write(path,calibrate(table,h,credit,config,prepared['currencies'],prepared['fingerprint']))
            record=read(path);assert record['fingerprint']==prepared['fingerprint']
            markers[str(path.relative_to(output))]=sha(path)
            print('CALIBRATED',h,credit,{m:(p['hidden_layers'],p['epochs']) for m,p in record['plans'].items()},flush=True)
    write(output/'selection_frozen.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'fingerprint':prepared['fingerprint'],'calibrations':markers,
        'rule':'All six selections saved before evaluating any deeper-model forecast'})


@threadpool_limits.wrap(limits=1)
def run_case(config,prepared,source,output,horizon,credit):
    started=time.monotonic();case=output/f'h{horizon}_credit{int(credit)}'
    frozen=read(output/'selection_frozen.json');assert frozen['fingerprint']==prepared['fingerprint']
    for name,digest in frozen['calibrations'].items():assert sha(output/name)==digest,name
    selection_hash=sha(case/'calibration.json')
    if (case/'complete.json').exists():
        marker=read(case/'complete.json');assert marker['fingerprint']==prepared['fingerprint']
        for name,digest in marker['outputs'].items():assert sha(case/name)==digest,name
        print('REUSE',case.name,flush=True);return
    table=pd.read_parquet(source/'inputs.parquet');plans=read(case/'calibration.json')['plans']
    currencies=prepared['currencies'];periods=table.index.get_level_values('period');names=table.index.get_level_values('currency')
    ids=names.map({c:i for i,c in enumerate(currencies)}).to_numpy(int)
    targets=table[f'target_{horizon}m'].to_numpy(float)
    support=pd.read_csv(source/'scored_support.csv').query('horizon == @horizon')
    origins=sorted(support.origin.unique());frames=[];fits=[];last=''
    checkpoint=case/'checkpoint.json'
    if checkpoint.exists():
        state=read(checkpoint)
        assert state['fingerprint']==prepared['fingerprint'] and state['calibration_sha256']==selection_hash
        for key in ['predictions','fits']:assert sha(case/state[key])==state[key+'_sha256']
        frames=[pd.read_parquet(case/state['predictions'])];fits=read(case/state['fits']);last=state['last_origin']
    for origin in [o for o in origins if o>last]:
        training=train_mask(table,horizon,origin,config['minimum_training_rows'])
        evaluation=score_mask(table,horizon,origin,training)
        assert set(names[evaluation])==set(support.loc[support.origin.eq(origin),'currency'])
        design=CoreDesign.fit(table,training,feature_names(credit),targets[training],ids[training])
        x,xt=design.transform(table.loc[training]),design.transform(table.loc[evaluation])
        y=design.target(targets[training]);w=balanced_weights(ids[training]);actual=targets[evaluation]
        latest=str((periods[training]+horizon).max());assert latest<=origin
        meta={'origin':origin,'training_rows':int(training.sum()),'scored_rows':int(evaluation.sum()),
              'latest_training_endpoint':latest,'design':design.metadata(),'models':[]}
        for model_name,plan in plans.items():
            predictions=[]
            for seed in config['seeds']:
                net=fit_deep(x,y,ids[training],plan['architecture'],sample_weight=w,
                             **settings(config,currencies,plan['hidden_layers'],seed,plan['epochs']))
                pred=design.inverse(net.predict(xt,ids[evaluation]));predictions.append(pred)
                frames.append(pd.DataFrame({'origin':origin,'currency':names[evaluation],
                    'horizon':horizon,'credit':credit,'model':model_name,'seed':seed,'actual':actual,'prediction':pred}))
                meta['models'].append({'model':model_name,'seed':seed,'hidden_layers':plan['hidden_layers'],
                                      'epochs':plan['epochs'],'parameter_count':net.parameter_count,
                                      'parameter_hash':parameter_hash(net.parameters)})
                if origin==origins[-1]:
                    np.savez_compressed(case/f'{model_name}_seed{seed}_parameters.npz',**net.parameters)
            frames.append(pd.DataFrame({'origin':origin,'currency':names[evaluation],
                'horizon':horizon,'credit':credit,'model':model_name,'seed':-1,'actual':actual,
                'prediction':np.mean(predictions,axis=0)}))
        fits.append(meta)
        if len(fits)%config['checkpoint_origins']==0 or origin==origins[-1]:
            combined=pd.concat(frames,ignore_index=True);previous=read(checkpoint) if checkpoint.exists() else None
            pred_name=f'checkpoint-{origin}.parquet';fit_name=f'checkpoint-{origin}.json'
            temporary=case/'checkpoint.tmp.parquet';combined.to_parquet(temporary,index=False);os.replace(temporary,case/pred_name)
            write(case/fit_name,fits)
            write(checkpoint,{'fingerprint':prepared['fingerprint'],'calibration_sha256':selection_hash,
                'last_origin':origin,'predictions':pred_name,'fits':fit_name,
                'predictions_sha256':sha(case/pred_name),'fits_sha256':sha(case/fit_name)})
            if previous:
                for key in ['predictions','fits']:
                    if previous[key] not in [pred_name,fit_name]:(case/previous[key]).unlink(missing_ok=True)
            print(f'PROGRESS {case.name}: {len(fits)}/{len(origins)} origins, {time.monotonic()-started:.1f}s',flush=True)
    predictions=pd.concat(frames,ignore_index=True)
    assert not predictions.duplicated(['origin','currency','model','seed']).any()
    for (model,seed),frame in predictions.groupby(['model','seed']):
        assert len(frame)==len(support),(model,seed)
    predictions.to_parquet(case/'predictions.parquet',index=False);write(case/'fits.json',fits)
    outputs=[case/'predictions.parquet',case/'fits.json',case/'calibration.json',*case.glob('*_parameters.npz')]
    write(case/'complete.json',{'fingerprint':prepared['fingerprint'],'horizon':horizon,'credit':credit,
        'elapsed_seconds':time.monotonic()-started,'outputs':{p.name:sha(p) for p in outputs}})
    print('COMPLETE',case.name,flush=True)


def summarize(config,prepared,source,output):
    frames=[];cases={}
    for h in config['horizons']:
        for credit in config['credit_modes']:
            case=output/f'h{h}_credit{int(credit)}';marker=read(case/'complete.json')
            assert marker['fingerprint']==prepared['fingerprint']
            for name,digest in marker['outputs'].items():assert sha(case/name)==digest,name
            cases[str((case/'complete.json').relative_to(ROOT))]=sha(case/'complete.json')
            frames.append(pd.read_parquet(case/'predictions.parquet'))
    deep=pd.concat(frames,ignore_index=True)
    original=pd.read_parquet(source/'primary_predictions.parquet')
    keys=['origin','currency','horizon','credit']
    target=original.loc[original.model.eq('random_walk'),keys+['actual']].set_index(keys).sort_index()
    for _,frame in deep.groupby(['model','seed']):
        actual=frame.set_index(keys)[['actual']].sort_index()
        pd.testing.assert_frame_equal(actual,target,check_dtype=False)
    for _,frame in deep.groupby(['model','horizon','credit']):
        seeds=frame.loc[frame.seed.ge(0)].groupby(keys).prediction.mean().sort_index()
        primary=frame.loc[frame.seed.eq(-1)].set_index(keys).prediction.sort_index()
        np.testing.assert_allclose(seeds,primary,rtol=0,atol=1e-12)
    combined=pd.concat([original,deep],ignore_index=True)
    summary,currency=summarize_core(combined,prepared['groups'])
    primary=combined.loc[combined.seed.eq(-1)]
    primary.to_parquet(output/'primary_predictions.parquet',index=False)
    summary.to_csv(output/'summary.csv',index=False);currency.to_csv(output/'currency_metrics.csv',index=False)
    clark_west_by_currency(primary).to_csv(output/'clark_west.csv',index=False)
    clark_west_by_currency(primary,hac_lag_rule=12).to_csv(output/'clark_west_hac12.csv',index=False)
    spec=importlib.util.spec_from_file_location('core_analysis',ROOT/'scripts/analyze_neural_project.py')
    analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
    records=[]
    for (h,credit),frame in primary.groupby(['horizon','credit']):
        for group in ['all','advanced','emerging_and_developing']:
            selected=frame if group=='all' else frame.loc[frame.currency.map(prepared['groups']).eq(group)]
            models,point,draws=analysis.bootstrapped_ratios(selected,config['bootstrap'])
            for model in [m for m in models if m.startswith(('nn_deep_','nn_wide_'))]:
                architecture=model.split('_')[-1]
                references=['random_walk','elastic_net','nn_'+architecture]
                if model.startswith('nn_deep_'):references.append('nn_wide_'+architecture)
                i=models.index(model)
                for reference in references:
                    j=models.index(reference);lo,hi=np.quantile(draws[:,i]-draws[:,j],[.025,.975])
                    records.append({'model':model,'reference':reference,'horizon':int(h),'credit':bool(credit),
                                    'group':group,'difference':float(point[i]-point[j]),'low':float(lo),'high':float(hi)})
        print('ANALYZED',h,credit,flush=True)
    pd.DataFrame(records).to_csv(output/'conditional_intervals.csv',index=False)
    exports=['primary_predictions.parquet','summary.csv','currency_metrics.csv','clark_west.csv','clark_west_hac12.csv','conditional_intervals.csv']
    write(output/'manifest.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'fingerprint':prepared['fingerprint'],'source_sha256':prepared['source_sha256'],'case_manifests':cases,
        'outputs':{name:sha(output/name) for name in exports},'checks':{
            'matched_keys_and_actuals':True,'seed_ensembles_verified':True,
            'all_calibrations_frozen_before_evaluation':True,'old_results_unchanged':True},
        'scope':'Historical development follow-up; conditional uncertainty, no formal neural p-values'})
    print('SUMMARY COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--calibrate-all',action='store_true')
    parser.add_argument('--case');parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args();config=read(CONFIG);prepared,source,output=prepare(config)
    if args.calibrate_all:calibrate_all(config,prepared,source,output)
    elif args.case:
        h,c=map(int,args.case.split(':'));assert h in config['horizons'] and c in [0,1]
        run_case(config,prepared,source,output,h,bool(c))
    elif args.summarize:summarize(config,prepared,source,output)
    else:parser.error('Choose --calibrate-all, --case H:C, or --summarize')


if __name__=='__main__':main()
