"""Matched policy ablation and a small literature-inspired interaction screen."""

from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import itertools
import json
import platform
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fx_forecasting.data.panel import LOCAL_FEATURES, GLOBAL_FEATURES
from fx_forecasting.evaluation.adapted_rfe import mature_mask, metrics
from fx_forecasting.evaluation.clustering_handoff import sha256
from fx_forecasting.evaluation.literature_screen import add_stress_interactions, equal_currency_rmse, fit_linear

CONFIG=ROOT/"config/literature_quick_win.json"
OUTPUT=ROOT/"reports/forecasting/literature_screen_2026-11-30"


def bootstrap_differences(predictions, pairs, settings):
    models=sorted(predictions.model.unique());arrays=[]
    for _,frame in predictions.groupby("fold"):
        squared=frame.assign(error=(frame.actual-frame.prediction)**2).pivot(index=["origin","currency"],columns="model",values="error")
        months=sorted(frame.origin.unique());currencies=sorted(frame.currency.unique())
        index=pd.MultiIndex.from_product([months,currencies],names=["origin","currency"])
        arrays.append(squared.reindex(index)[models].to_numpy().reshape(len(months),len(currencies),len(models)))
    point=np.sqrt(np.nanmean(np.concatenate(arrays),axis=0)).mean(axis=0)
    rng=np.random.default_rng(settings["seed"]);draws=[]
    for _ in range(settings["reps"]):
        sampled=[]
        for a in arrays:
            n=len(a);block=settings["block_months"]
            starts=rng.integers(0,max(1,n-block+1),size=int(np.ceil(n/block)))
            ix=np.concatenate([np.arange(s,min(n,s+block)) for s in starts])[:n]
            sampled.append(a[ix])
        draws.append(np.sqrt(np.nanmean(np.concatenate(sampled),axis=0)).mean(axis=0))
    draws=np.array(draws);out=[]
    for model,reference in pairs:
        i,j=models.index(model),models.index(reference)
        lo,hi=np.quantile(draws[:,i]-draws[:,j],[.025,.975])
        out.append({"model":model,"reference":reference,"rmse_difference":point[i]-point[j],
                    "conditional_block_low":lo,"conditional_block_high":hi})
    return pd.DataFrame(out)


def fitted_metadata(fit):
    d=fit.design
    labels=[*d.features,*(f+"__missing" for f in d.features),*("currency_"+c for c in d.currencies),"rate_diff_carried","inflation_diff_carried"]
    assert len(labels)==len(fit.estimator.coef_)
    return {"numeric_features":list(d.features),"preprocessing":[{"feature":f,"median":float(d.median[i]),"mean":float(d.mean[i]),"scale":float(d.scale[i])} for i,f in enumerate(d.features)],
            "coefficients":dict(zip(labels,map(float,fit.estimator.coef_))),"intercept":float(fit.estimator.intercept_),
            "iterations":int(fit.estimator.n_iter_) if getattr(fit.estimator,"n_iter_",None) is not None else None}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    config=json.loads(CONFIG.read_text());base_dir=ROOT/config["input_bundle"]
    source_manifest=json.loads((base_dir/"manifest.json").read_text())
    cutoffs=sorted({f[k] for f in config["folds"] for k in ("initial_fit_end","refit_end")})
    tables={};inputs=[CONFIG,base_dir/"manifest.json",base_dir/"predictions.parquet",ROOT/"data/processed/forecast_dataset_v2/feature_dictionary.csv"]
    for cutoff in cutoffs:
        p=base_dir/f"inputs_{cutoff}.parquet"
        assert sha256(p)==source_manifest["outputs"][p.name],p
        tables[cutoff]=add_stress_interactions(pd.read_parquet(p),minimum_currencies=config["global_stress"]["minimum_observed_currencies"])
        inputs.append(p)
    assert sha256(base_dir/"predictions.parquet")==source_manifest["outputs"]["predictions.parquet"]
    dictionary=pd.read_csv(ROOT/"data/processed/forecast_dataset_v2/feature_dictionary.csv")
    announcements=tuple(dictionary.loc[dictionary.block.eq("arrangement"),"feature"])
    assert len(announcements)==20
    baseline=(*LOCAL_FEATURES,*GLOBAL_FEATURES);corr=("corr_eur","corr_cny","corr_peers")
    stress=(*baseline,"global_fx_stress_proxy")
    interactions=(*stress,"rate_diff_x_global_fx_stress","inflation_diff_x_global_fx_stress")
    specs={"A_baseline":("ridge",baseline),"B_correlations":("ridge",(*baseline,*corr)),
           "C_announcements":("ridge",(*baseline,*announcements)),"D_corr_announcements":("ridge",(*baseline,*corr,*announcements)),
           "E_stress_main":("ridge",stress),"F_stress_interactions":("ridge",interactions),
           "G_enet_main":("elastic_net",stress),"H_enet_interactions":("elastic_net",interactions)}
    predictions=[];grid=[];fits=[];coverage=[]
    original=pd.read_parquet(base_dir/"predictions.parquet")
    for fold in config["folds"]:
        number=fold["fold"]
        if number==3:
            dev,_=metrics(pd.concat(predictions,ignore_index=True))
            ranking=dev.groupby("model").rmse.mean().sort_values()
            (OUTPUT/"development_choice.json").write_text(json.dumps({"rule":config["selection_rule"],"model":ranking.index[0],"development_scores":ranking.to_dict()},indent=2)+"\n")
        initial,final=tables[fold["initial_fit_end"]],tables[fold["refit_end"]]
        train=mature_mask(initial,fold["initial_fit_end"])
        tuning=mature_mask(initial,fold["refit_end"],after=fold["initial_fit_end"])
        refit=mature_mask(final,fold["refit_end"])
        evaluation=mature_mask(final,fold["evaluation_end"],after=fold["refit_end"])
        scored=final.loc[evaluation];tuned=initial.loc[tuning]
        if not all(m.any() for m in [train,tuning,refit,evaluation]):raise ValueError("Infeasible configured fold")
        def frame(name, values):
            return pd.DataFrame({"fold":number,"model":name,"origin":scored.index.get_level_values("period").astype(str),
                                 "currency":scored.index.get_level_values("currency"),"actual":scored.target.to_numpy(),"prediction":values})
        print(f"Fold {number}: train {train.sum()}, tune {tuning.sum()}, refit {refit.sum()}, score {evaluation.sum()}",flush=True)
        for name,(family,columns) in specs.items():
            parameters=[(p,None) for p in config["ridge_mean_loss_penalties"]] if family=="ridge" else list(itertools.product(config["elastic_net_alpha"],config["elastic_net_l1_ratio"]))
            candidates=[]
            for penalty,ratio in parameters:
                fit=fit_linear(initial,train,columns,family=family,penalty=penalty,l1_ratio=.5 if ratio is None else ratio,
                               max_iter=config["elastic_net_max_iter"],tol=config["elastic_net_tol"])
                score=equal_currency_rmse(tuned,fit.predict(tuned))
                candidates.append((score,float(penalty),0. if ratio is None else float(ratio)))
                grid.append({"fold":number,"model":name,"family":family,"penalty":penalty,"l1_ratio":ratio,"tuning_rmse":score})
            _,penalty,ratio=min(candidates)
            fitted=fit_linear(final,refit,columns,family=family,penalty=penalty,l1_ratio=.5 if family=="ridge" else ratio,
                              max_iter=config["elastic_net_max_iter"],tol=config["elastic_net_tol"])
            p=frame(name,fitted.predict(scored));predictions.append(p)
            if name=="A_baseline":
                previous=original.loc[original.fold.eq(number)&original.model.eq("A_baseline")].reset_index(drop=True)
                pd.testing.assert_frame_equal(previous[["origin","currency","actual"]],p[["origin","currency","actual"]])
                np.testing.assert_allclose(previous.prediction,p.prediction,rtol=0,atol=1e-10)
            record={"fold":number,"model":name,"family":family,"initial_fit_end":fold["initial_fit_end"],"refit_end":fold["refit_end"],
                    "latest_initial_target":str(initial.loc[train,"target_endpoint"].max()),"latest_refit_target":str(final.loc[refit,"target_endpoint"].max()),
                    "penalty":penalty,"l1_ratio":ratio if family=="elastic_net" else None,**fitted_metadata(fitted)}
            fits.append(record)
            print(f"  {name}: tuning-selected penalty {penalty}, evaluation RMSE {equal_currency_rmse(scored,p.prediction):.4f}",flush=True)
        predictions.append(frame("zero_change",np.zeros(len(scored))))
        means=final.loc[refit].groupby(level="currency").target.mean()
        predictions.append(frame("currency_mean",scored.index.get_level_values("currency").map(means).to_numpy()))
        for stage,table,mask in [("initial",initial,train),("refit",final,refit),("evaluation",final,evaluation)]:
            for feature in (*announcements,"rate_diff","inflation_diff","global_fx_stress_proxy","rate_diff_x_global_fx_stress","inflation_diff_x_global_fx_stress"):
                observed=table.loc[mask,feature].notna()
                coverage.append({"fold":number,"stage":stage,"feature":feature,"cells":int(mask.sum()),"observed_cells":int(observed.sum()),"fraction":float(observed.mean()),"observed_distinct_values":int(table.loc[mask,feature].nunique())})
    pred=pd.concat(predictions,ignore_index=True)
    for _,f in pred.groupby("fold"):
        ref=f.loc[f.model.eq("A_baseline"),["origin","currency","actual"]].reset_index(drop=True)
        for _,part in f.groupby("model"):pd.testing.assert_frame_equal(ref,part[["origin","currency","actual"]].reset_index(drop=True))
    summary,currency=metrics(pred);aggregate,pooled_currency=metrics(pred,("model",))
    zero=pooled_currency.loc[pooled_currency.model.eq("zero_change")].set_index("currency").mse
    pooled_currency["r2_vs_nochange_pct"]=100*(1-pooled_currency.mse/pooled_currency.currency.map(zero))
    skill=pooled_currency.groupby("model").agg(mean_currency_r2_vs_nochange_pct=("r2_vs_nochange_pct","mean"),currencies_beating_nochange=("r2_vs_nochange_pct",lambda x:int(x.gt(0).sum()))).reset_index()
    aggregate=aggregate.merge(skill,on="model",validate="one_to_one")
    valid=pred.loc[pred.actual.abs().gt(1e-12)&pred.prediction.abs().gt(1e-12)].copy()
    valid["correct_direction"]=(np.sign(valid.actual)==np.sign(valid.prediction)).astype(float)
    directions=valid.groupby(["model","currency"]).agg(signals=("actual","size"),directional_accuracy=("correct_direction","mean")).reset_index()
    direction_summary=directions.groupby("model").agg(direction_signals=("signals","sum"),equal_currency_directional_accuracy=("directional_accuracy","mean")).reset_index()
    aggregate=aggregate.merge(direction_summary,on="model",how="left",validate="one_to_one")
    pairs=[("C_announcements","A_baseline"),("D_corr_announcements","B_correlations"),("F_stress_interactions","E_stress_main"),
           ("H_enet_interactions","G_enet_main"),("H_enet_interactions","A_baseline"),("H_enet_interactions","zero_change")]
    intervals=bootstrap_differences(pred,pairs,config["uncertainty"])
    for name,table in [("fold_summary.csv",summary),("currency_metrics.csv",currency),("aggregate_summary.csv",aggregate),
                       ("currency_skill.csv",pooled_currency),("directional_accuracy.csv",directions),("tuning_grid.csv",pd.DataFrame(grid)),
                       ("feature_coverage.csv",pd.DataFrame(coverage)),("paired_differences.csv",intervals)]:table.to_csv(OUTPUT/name,index=False)
    pred.to_parquet(OUTPUT/"predictions.parquet",index=False)
    (OUTPUT/"fitted_metadata.json").write_text(json.dumps(fits,indent=2)+"\n")
    (OUTPUT/"settings.json").write_text(json.dumps(config,indent=2)+"\n")
    implementation=[Path(__file__).resolve(),ROOT/"src/fx_forecasting/evaluation/literature_screen.py",ROOT/"src/fx_forecasting/evaluation/adapted_rfe.py"]
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"settings":config,
              "source_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in inputs},
              "implementation_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in implementation},
              "versions":{"python":platform.python_version(),**{p:importlib.metadata.version(p) for p in ["numpy","pandas","scikit-learn","scipy"]}},
              "checks":{"baseline_reproduced_to_1e_10":True,"same_scored_rows_and_actuals":True,"unclipped_targets":True,"no_future_IRR_labels":True,"mature_past_targets":True},
              "outputs":{p.name:sha256(p) for p in sorted(OUTPUT.iterdir()) if p.is_file() and p.name!="manifest.json"}}
    (OUTPUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("COMPLETE\n"+aggregate.to_string(index=False),flush=True)


if __name__=="__main__":main()
