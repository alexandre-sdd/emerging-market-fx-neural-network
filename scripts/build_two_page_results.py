"""Visual two-page update: policy/clustering work and the feature-selection link."""

from pathlib import Path
from datetime import datetime, timezone
from xml.sax.saxutils import escape
import hashlib
import json
import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"reports/forecasting/nicole_adapted_2026-11-17"
ASSETS = ROOT/"docs/reports/assets"
MD = ROOT/"docs/reports/two_page_results_2026-11-17.md"
PDF = ROOT/"output/pdf/fx_clustering_results_2026-11-17.pdf"
PREFIX = "two_page_results_2026-11-17"
INK, SLATE, TEAL, BLUE = "#16384a", "#526777", "#17847c", "#2d668d"
PALE, BORDER, WARM, ORANGE = "#f1f6f8", "#dce6eb", "#fbf1e8", "#aa5b31"
MODEL_LABELS = {
    "A_baseline":"Original 10", "D_corr_policy":"+ correlations & policy",
    "F_all43":"All 43 features", "G_rfe10":"RFE 10, pooled",
    "I_cluster_rfe10":"RFE 10, 3 clusters", "own_fx_ridge":"Own-FX Ridge",
    "zero_change":"Zero change", "currency_mean":"Currency mean",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_figure(fig, name, background="white"):
    path = ASSETS/f"{PREFIX}_{name}"
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor=background)
    fig.savefig(path.with_suffix(".svg"), facecolor=background)
    plt.close(fig)
    return path.with_suffix(".png")


def positive_record(currency, registry, settings, fields):
    return any(isinstance(v, (int, float)) and v > 0
               for event in registry["events"] if event["currency"] == currency
               for f in fields
               for v in [settings["arrangement_feature_updates"][event["id"]].get(f)])


def coverage_figure(old_registry, registry, old_settings, settings):
    countries = ["CHF","CZK","DKK","BAM","MAD","SGD","HUF","MYR"]
    families = {
        "Floor":("announced_eur_floor_active",),
        "Peg/board\nor EUR link":("announced_currency_board","announced_usd_peg_active","announced_eur_peg_active","announced_eur_stability_target"),
        "Basket/\nband":("announced_basket_reference","announced_usd_daily_band_pct","announced_eur_band_pct","announced_neer_band_policy","announced_exchange_band_active","announced_basket_band_pct"),
        "Float/\ncrawl":("announced_floating_regime","announced_managed_float","announced_crawl_active"),
    }
    values = np.zeros((len(countries), len(families)), dtype=int)
    for i,currency in enumerate(countries):
        for j,fields in enumerate(families.values()):
            if positive_record(currency,old_registry,old_settings,fields): values[i,j]=1
            elif positive_record(currency,registry,settings,fields): values[i,j]=2
    fig,ax=plt.subplots(figsize=(248/72,186/72))
    fig.subplots_adjust(left=.17,right=.99,bottom=.17,top=.79)
    for i in range(len(countries)):
        ax.axhline(i+.5,color=BORDER,lw=.5,zorder=0)
        for j in range(len(families)):
            ax.scatter(j,i,s=49 if values[i,j] else 17,
                       facecolor={0:"white",1:BLUE,2:TEAL}[values[i,j]],
                       edgecolor={0:BORDER,1:BLUE,2:TEAL}[values[i,j]],linewidth=.8)
    ax.set(xticks=range(len(families)),xticklabels=list(families),
           yticks=range(len(countries)),yticklabels=countries,xlim=(-.65,3.65),ylim=(7.6,-.6))
    ax.xaxis.tick_top();ax.tick_params(axis="both",length=0,labelsize=8,pad=6)
    for label in ax.get_yticklabels():label.set_color(INK)
    for label in ax.get_xticklabels():label.set_color(SLATE)
    for spine in ax.spines.values():spine.set_visible(False)
    for x,color,label in [(.10,BLUE,"Already encoded"),(.46,TEAL,"Added"),(.68,"white","No positive record")]:
        fig.add_artist(plt.Line2D([x],[.045],marker="o",markersize=4.5,
                                 color=BORDER if color=="white" else color,markerfacecolor=color,
                                 linestyle="None",transform=fig.transFigure))
        fig.text(x+.025,.045,label,fontsize=6.5,color=SLATE,va="center")
    return save_figure(fig,"policy_coverage"),{c:{f:int(values[i,j]) for j,f in enumerate(families)} for i,c in enumerate(countries)}


def chf_figure(monthly):
    data=monthly.loc[monthly.origin_month.between("2010-01","2021-12")].copy()
    x=pd.PeriodIndex(data.origin_month,freq="M").to_timestamp(how="end")
    fig,ax=plt.subplots(figsize=(258/72,178/72))
    fig.subplots_adjust(left=.15,right=.98,bottom=.23,top=.95)
    ax.axvspan(pd.Timestamp("2011-09-06"),pd.Timestamp("2015-01-15"),color="#edf1e6",zorder=0)
    ax.axvline(pd.Timestamp("2015-01-15"),color=ORANGE,lw=.8,ls="--")
    ax.plot(x,data.corr_9m_raw,color=BLUE,lw=1.5,label="Raw vs USD")
    ax.plot(x,data.corr_9m_median_adjusted,color=TEAL,lw=1.05,alpha=.85,label="Median-adjusted")
    ax.axhline(0,color=BORDER,lw=.7,zorder=0)
    ax.text(pd.Timestamp("2013-03-01"),1.08,"EUR floor",fontsize=7.5,color=SLATE,ha="center")
    ax.annotate("Jan 2015 exit",xy=(pd.Timestamp("2015-01-31"),-.335),
                xytext=(pd.Timestamp("2017-03-01"),-.94),fontsize=7,color=ORANGE,
                arrowprops={"arrowstyle":"-","color":ORANGE,"lw":.7})
    ax.annotate("2021: high again",xy=(pd.Timestamp("2021-07-31"),.93),
                xytext=(pd.Timestamp("2017-11-01"),.18),fontsize=7,color=BLUE,
                bbox={"boxstyle":"round,pad=.15","fc":"white","ec":"none","alpha":.95},
                arrowprops={"arrowstyle":"-","color":BLUE,"lw":.7})
    ax.set_ylim(-1.07,1.18);ax.set_yticks([-1,0,1])
    ax.set_ylabel("9-month correlation",fontsize=7.5,color=SLATE,labelpad=3)
    ax.set_xticks(pd.to_datetime(["2011-01-01","2015-01-01","2021-01-01"]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelsize=7.5,colors=SLATE,length=3)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False,
              fontsize=6.9,handlelength=1.5,columnspacing=1)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color(BORDER)
    return save_figure(fig,"chf_eur")


def result_figure(aggregate):
    models=["A_baseline","F_all43","I_cluster_rfe10","currency_mean"]
    labels=["Original model\n10 inputs","Expanded model\n43 inputs",
            "Selection + currency groups\n10 inputs per group","Simple historical average\none average per currency"]
    fig,ax=plt.subplots(figsize=(528/72,176/72))
    fig.subplots_adjust(left=.38,right=.96,bottom=.21,top=.96)
    values=aggregate.loc[models,"rmse"].to_numpy()
    assert np.isfinite(values).all() and ((values>=0)&(values<5.3)).all()
    ax.barh(range(4),values,height=.48,color=["#80929e",TEAL,BLUE,INK],zorder=3)
    for i,value in enumerate(values):
        ax.text(value+.07,i,f"{value:.3f}",fontsize=10,color=INK,va="center",fontweight="bold")
    ax.set(xlim=(0,5.45),ylim=(3.65,-.65),yticks=range(4),yticklabels=labels,xticks=range(6))
    ax.tick_params(axis="y",length=0,pad=12,labelsize=9.3,colors=INK)
    ax.tick_params(axis="x",length=3,labelsize=8,colors=SLATE)
    ax.set_xlabel("Forecast error (RMSE)  |  lower is better",fontsize=8.8,color=SLATE,labelpad=6)
    ax.spines[["top","right","left"]].set_visible(False);ax.spines["bottom"].set_color(BORDER)
    ax.grid(axis="x",color=BORDER,linewidth=.5,zorder=0)
    return save_figure(fig,"forecast_rmse")


def uncertainty_figure(ci):
    fig,ax=plt.subplots(figsize=(146/72,74/72))
    ax.set_facecolor(PALE)
    fig.subplots_adjust(left=.12,right=.92,bottom=.40,top=.83)
    ax.axvline(0,color="#aebdc6",lw=.9,ls="--")
    ax.plot([ci.paired_block_low,ci.paired_block_high],[0,0],color=BLUE,lw=2.2)
    for v in [ci.paired_block_low,ci.paired_block_high]:ax.plot([v,v],[-.12,.12],color=BLUE,lw=1)
    ax.scatter([ci.rmse_difference],[0],color=BLUE,s=27,zorder=3)
    ax.set(xlim=(-.14,.07),ylim=(-.4,.4),xticks=[-.10,0,.05],xticklabels=["-0.10","0","+0.05"],yticks=[])
    ax.tick_params(axis="x",labelsize=7,colors=SLATE,length=2)
    ax.spines[["top","right","left"]].set_visible(False);ax.spines["bottom"].set_color(BORDER)
    ax.set_xlabel("Cluster RFE - baseline RMSE",fontsize=6.8,color=SLATE,labelpad=4)
    return save_figure(fig,"uncertainty",background=PALE)


def paragraph(c,text,x,top,width,size=9.4,leading=None,color=INK,bold=False,limit=None):
    style=ParagraphStyle("block",fontName="Helvetica-Bold" if bold else "Helvetica",
                         fontSize=size,leading=leading or size*1.30,textColor=colors.HexColor(color))
    p=Paragraph(text,style);_,height=p.wrap(width,1000)
    if limit is not None and height>limit:raise ValueError(f"Text overflow: {height:.1f} > {limit}: {text[:80]}")
    p.drawOn(c,x,top-height)
    return top-height


def box(c,x,y,w,h,fill=PALE):
    c.setFillColor(colors.HexColor(fill));c.roundRect(x,y,w,h,5,stroke=0,fill=1)


def image(c,path,x,y,w,h):
    c.drawImage(ImageReader(str(path)),x,y,width=w,height=h,mask="auto")


def footer(c,page):
    c.setStrokeColor(colors.HexColor(BORDER));c.line(42,34,570,34)
    c.setFont("Helvetica",7.5);c.setFillColor(colors.HexColor(SLATE))
    c.drawString(42,21,"Group COST 2 | FX research | 17 November 2026");c.drawRightString(570,21,f"{page} / 2")


def main():
    ASSETS.mkdir(parents=True,exist_ok=True);PDF.parent.mkdir(parents=True,exist_ok=True)
    registry=json.loads((ROOT/"config/currency_policy_events.json").read_text())
    old_registry=json.loads((ROOT/"config/currency_arrangement_events.json").read_text())
    settings=json.loads((ROOT/"config/forecast_dataset_v2.json").read_text())
    old_settings=json.loads((ROOT/"config/forecast_dataset.json").read_text())
    audit=pd.read_csv(ROOT/"data/processed/forecast_dataset_v2/currency_policy_audit.csv")
    dataset=json.loads((ROOT/"data/processed/forecast_dataset_v2/manifest.json").read_text())
    historical=json.loads((ASSETS/"weekly_progress_2026-11-16_evidence.json").read_text())
    monthly=pd.read_csv(ROOT/"reports/clustering/context/chf_eur/monthly.csv")
    aggregate=pd.read_csv(SOURCE/"aggregate_summary.csv").set_index("model")
    selection=pd.read_csv(SOURCE/"selected_features.csv")
    noise=pd.read_csv(SOURCE/"noise_aggregate.csv")
    intervals=pd.read_csv(SOURCE/"paired_block_intervals.csv")
    metrics=pd.read_csv(SOURCE/"currency_metrics.csv")
    evidence_path=ASSETS/f"{PREFIX}_evidence.json"
    prior_evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else {}
    inventory=json.loads((ROOT/"config/feature_study_inventory.json").read_text())
    notebook_path=ROOT/inventory["notebook_recovery"]["archived_notebook"]
    notebook=json.loads(notebook_path.read_text())
    tree=ast.parse("".join(notebook["cells"][32]["source"]))
    fixed=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
                               and any(isinstance(t,ast.Name) and t.id=="FIX" for t in n.targets)))["10 from RFE"]
    scopes={f["id"]:f["scope"] for f in inventory["notebook_features"]}
    assert len(fixed)==10 and all(scopes[f]=="global" for f in fixed)
    test_count=prior_evidence.get("checks",{}).get("suite_passed")
    if test_count is None:raise ValueError("Need recorded test evidence before authoring report")
    assert len(audit)==42 and audit.in_forecasting_roster.sum()==39
    assert len(registry["events"])==42 and len(old_registry["events"])==10
    assert len(dataset["local_features"])+len(dataset["global_features"])==43
    raw_episodes={r["episode"]:r for r in historical["chf_eur_episodes"] if r["return_view"]=="raw"}
    floor=next(r for name,r in raw_episodes.items() if name.startswith("Floor:"))
    shock=raw_episodes["Nine-month windows containing January 2015"]
    counter=raw_episodes["Counterexample: 2021, floor absent"]
    for r in [floor,shock,counter]:
        values=monthly.loc[monthly.origin_month.between(r["start"],r["end"]),"corr_9m_raw"].dropna()
        assert len(values)==r["endpoints"] and abs(values.mean()-r["mean"])<1e-9
    ci=intervals.loc[intervals.model.eq("I_cluster_rfe10")&intervals.reference.eq("A_baseline")].iloc[0]
    improvement=100*(1-aggregate.loc["I_cluster_rfe10","rmse"]/aggregate.loc["A_baseline","rmse"])
    noise_changes={model:100*(noise.loc[noise.model.eq(model)&noise.noise_scale.eq(.1),"rmse"].mean()/aggregate.loc[model,"rmse"]-1)
                   for model in ["A_baseline","F_all43","G_rfe10"]}
    assert max(noise_changes.values())<.1
    pooled=selection.loc[selection.model.eq("G_rfe10")&selection.stage.eq("refit")]
    consistent=pooled.groupby("feature").fold.nunique().loc[lambda x:x.eq(3)].index.tolist()
    selected_refits=selection.loc[selection.model.isin(["G_rfe10","I_cluster_rfe10"])&selection.stage.eq("refit")]
    arrangement=set(pd.read_csv(ROOT/"data/processed/forecast_dataset_v2/feature_dictionary.csv").query("block=='arrangement'").feature)
    announcement_count=len(set(selected_refits.feature)&arrangement)
    assert len(consistent)==7 and announcement_count==0
    latest=metrics.loc[metrics.fold.eq(3)].set_index(["model","currency"])
    beats=int((latest.loc["I_cluster_rfe10","rmse"]<latest.loc["zero_change","rmse"]).sum())
    figures={}
    figures["policy"],coverage=coverage_figure(old_registry,registry,old_settings,settings)
    figures["chf"]=chf_figure(monthly)
    figures["rmse"]=result_figure(aggregate)
    figures["uncertainty"]=uncertainty_figure(ci)
    c=canvas.Canvas(str(PDF),pagesize=letter)
    c.setTitle("Economic context for currency clusters")
    c.setAuthor("Group COST 2")

    # Page 1: policy data and interpretation.
    paragraph(c,"POLICY DATA / CLUSTERING &amp; ECONOMIC CONTEXT",42,753,528,8.3,color=TEAL,bold=True)
    paragraph(c,"Economic context for currency clusters",42,729,528,24,28,bold=True,limit=32)
    paragraph(c,"From policy explanations to dated forecasting inputs",42,695,528,11,color=SLATE)
    box(c,42,632,528,46)
    paragraph(c,"<b>Main contribution:</b> a broader, traceable policy dataset and concrete explanations of changing currency relationships. Forecast gains remain uncertain.",55,666,502,10.6,14,limit=30)
    cards=[("39 + 3","currencies audited","39 forecasting; 3 descriptive"),
           ("42","public records","10 before; 16 currencies now"),
           ("43","predictor types","30 before; 13 added policy fields"),
           (str(test_count),"passing tests","Timing, masks and targets")]
    for i,(value,label,detail) in enumerate(cards):
        x=42+i*135;box(c,x,548,123,68)
        paragraph(c,value,x+10,607,105,22,25,color=TEAL,bold=True)
        paragraph(c,label,x+10,578,105,9.1,11,bold=True)
        paragraph(c,detail,x+10,562,105,7.2,8.4,color=SLATE,limit=18)
    paragraph(c,"01  Policies now have explicit, dated features",42,531,528,12.3,bold=True)
    paragraph(c,"The audit adds missing mechanisms while preserving the forecasting roster.",42,511,528,9.3,color=SLATE)
    paragraph(c,"A. Selected policy-coverage examples",42,493,248,9.7,bold=True)
    paragraph(c,"B. CHF/EUR: policy dates and correlation",312,493,258,9.7,bold=True)
    image(c,figures["policy"],42,289,248,186)
    image(c,figures["chf"],312,296,258,178)
    paragraph(c,"Dots summarize positive assertions across selected events, not current regimes. Empty cells are gaps in this ledger.",46,293,240,8.0,10.3,color=SLATE,limit=43)
    for j,(r,label) in enumerate([(floor,"Floor windows"),(shock,"Shock windows"),(counter,"2021, no floor")]):
        x=312+j*86
        paragraph(c,f"{r['mean']:.3f}",x+3,295,82,15,18,color=BLUE,bold=True)
        paragraph(c,label,x+3,274,82,7.4,9.2,color=SLATE)
        paragraph(c,f"n = {r['endpoints']}",x+3,263,82,7,9,color=SLATE)
    paragraph(c,"Raw-return means. High correlation also occurs without the floor; selected windows are descriptive.",312,248,258,8.1,10.3,color=SLATE,limit=32)
    paragraph(c,"02  What was known then, and what we learn later",42,215,528,12.0,bold=True)
    box(c,42,94,255,103);box(c,309,94,261,103)
    paragraph(c,"USED TO MAKE FORECASTS",54,184,231,8.5,color=TEAL,bold=True)
    paragraph(c,"Add a policy after it is announced and begins.<br/><b>Example:</b> the CHF floor enters in September 2011. Its removal appears only from January 2015.",54,166,231,9.1,12,limit=65)
    paragraph(c,"USED TO EXPLAIN PAST CLUSTERS",321,184,237,8.5,color=BLUE,bold=True)
    paragraph(c,"Later studies label past periods as a peg or a float. These labels help explain clusters. They stay out of forecasts so the model cannot use future information.",321,166,237,9.1,12,limit=65)
    paragraph(c,"1994-01 to 2026-08 | 15,288 forecasting currency-month rows | 39-currency neural axis preserved",42,81,528,8.0,color=SLATE)
    paragraph(c,"Sources: BIS sample, public policy registry, SNB announcements and IRR releases. Floor means: Jun 2012-Dec 2014; shock: Jan-Sep 2015; counterexample: 2021.",42,61,528,7.1,9,color=SLATE,limit=20)
    footer(c,1);c.showPage()

    # Page 2: one comparison, two findings and a concrete next step.
    paragraph(c,"FORECASTING TEST / RESULTS AND NEXT STEP",42,753,528,8.3,color=TEAL,bold=True)
    paragraph(c,"Do the new inputs improve forecasts?",42,729,528,24,28,bold=True,limit=32)
    paragraph(c,"39 currencies | Three-month forecasts | Three testing periods, 2017-2026",42,695,528,10.5,color=SLATE)
    box(c,42,632,528,46)
    paragraph(c,"<b>Not reliably yet.</b> Adding inputs and currency groups produces only small gains. A simple forecast based on each currency's past average still performs best.",55,666,502,10.6,14,limit=30)
    paragraph(c,"1  Compare four ways to make the same forecast",42,614,528,12,bold=True)
    paragraph(c,"Lower bars mean smaller errors. The small differences are the main finding.",42,593,528,9.8,color=SLATE)
    image(c,figures["rmse"],42,397,528,176)
    paragraph(c,"RMSE in percent log-change units, averaged across currencies; lower is better. Same 4,172 targets per model. The simple benchmark uses each currency's training-period average change.",42,385,528,8.3,10.8,color=SLATE,limit=24)
    paragraph(c,f"The grouped ten-input model reduces error by {improvement:.1f}% versus the original model. Its uncertainty range includes no improvement, so this is not convincing evidence of a gain.",42,357,528,9.6,12.4,limit=27)
    paragraph(c,"2  What did selecting the inputs tell us?",42,317,528,12,bold=True)
    paragraph(c,"Feature selection (RFE) ranks the 43 inputs using past data and keeps ten for the forecast.",42,295,528,9.6,12.4,color=SLATE,limit=26)
    box(c,42,173,255,94);box(c,309,173,261,94)
    paragraph(c,"Link to the Chinese yuan kept",54,254,231,10.7,color=BLUE,bold=True)
    paragraph(c,"The model kept the measure of how closely currencies move with the Chinese yuan in all three rounds.",54,233,231,9.5,12.5,limit=51)
    paragraph(c,"Policy events not chosen",321,254,237,10.7,color=TEAL,bold=True)
    paragraph(c,"No dated policy-announcement field was selected. Limited coverage may be one reason. Their value for forecasting remains unproven.",321,233,237,9.5,12.5,limit=51)
    paragraph(c,"<b>Noise check:</b> ten repeats with small random input changes (10% of training variation) raised mean error by less than 0.1% in three models trained across all currencies. The fits stayed fixed; we still need to test input selection and currency groups after retraining.",42,161,528,9.1,11.8,limit=37)
    box(c,42,65,528,50,fill=WARM)
    paragraph(c,"3  Next: test the added policy information more carefully",54,105,504,10.7,color=ORANGE,bold=True)
    paragraph(c,"Fill gaps in the dated policy records, vary publication delays and test windows, and repeat selection with noisy training data before increasing model complexity.",54,87,504,8.9,11.3,limit=24)
    paragraph(c,"Exploratory results on revised historical data. All 12 models, uncertainty details and the feature-study link are in the companion Markdown.",42,48,528,6.9,8.4,color=SLATE,limit=10)
    footer(c,2);c.save()

    # Editable companion uses the same figures and reconciled data.
    lines=["# Economic context for currency clusters","","17 November 2026 | Group COST 2 | Visual two-page update","",
           "**Main contribution:** a broader, traceable policy dataset and concrete explanations of changing currency relationships. Forecast gains remain uncertain.","",
           "| Audited currencies | Selected public records | Predictor types | Pipeline tests |","| --- | --- | --- | --- |",
           f"| 39 forecasting + 3 descriptive | 10 to 42, across 16 currencies | 30 to 43; 13 added policy fields | {test_count} passed |","",
           "## 1. Policy data and clustering interpretation","",
           "The audit identifies missing floors, pegs, boards, bands, baskets and crawl/float assertions while preserving the 39-currency forecasting roster. AED, HKD and SAR remain descriptive extensions.","",
           f"![Policy coverage: existing and newly encoded families](assets/{figures['policy'].name})","",
           "Examples summarize positive assertions across the selected event history, not current regimes. Empty cells do not establish that a policy never existed. The 42-record ledger is incomplete.","",
           f"![CHF/EUR trailing correlations with floor and exit dates](assets/{figures['chf'].name})","",
           f"**CHF/EUR evidence:** mean raw nine-month correlation is **{floor['mean']:.3f}** during fully post-introduction floor windows (Jun 2012-Dec 2014, n={floor['endpoints']}), **{shock['mean']:.3f}** for windows containing January 2015 (n={shock['endpoints']}), and **{counter['mean']:.3f}** in 2021 without the floor (n={counter['endpoints']}). High correlation alone cannot identify a peg. These retrospectively selected comparisons are descriptive, not causal tests.","",
           "**Used to make forecasts:** add a policy after it is announced and begins. For example, the CHF floor enters in September 2011. Its removal appears only from January 2015.","",
           "**Used to explain past clusters:** later studies label past periods as a peg or a float. These labels help explain clusters. They stay out of forecasts so the model cannot use future information.","",
           "Dataset: January 1994-August 2026, 15,288 forecasting currency-month rows, 39 local plus four shared predictor types, and the original fixed neural currency axis.","","---","",
           "## 2. Do the new inputs improve forecasts?","",
           "**Not reliably yet.** Adding inputs and currency groups produces only small gains. A simple forecast based on each currency's past average still performs best.","",
           "### Compare four ways to make the same forecast","",
           "We predict currency changes three months ahead. All methods use the same 39 currencies and 4,172 observed targets, across testing periods in 2017-19, 2020-22 and 2023-26.","",
           f"![Four forecasting approaches: errors are close and the historical-average benchmark leads](assets/{figures['rmse'].name})","",
           "The error score is the mean per-currency RMSE in percent log-change units; lower is better. The simple historical-average forecast uses each currency's own average three-month change from its training data. The bars start at zero to show the size of the differences.","",
           f"The grouped ten-input model reduces error from **{aggregate.loc['A_baseline','rmse']:.3f}** to **{aggregate.loc['I_cluster_rfe10','rmse']:.3f}**, a **{improvement:.1f}%** improvement over the original model. The expanded 43-input model scores **{aggregate.loc['F_all43','rmse']:.3f}**. The simple average forecast is better at **{aggregate.loc['currency_mean','rmse']:.3f}**.","",
           f"The grouped model's improvement is uncertain: its error difference versus the original model is **{ci.rmse_difference:+.3f}**, with a conditional 95% interval of **[{ci.paired_block_low:+.3f}, {ci.paired_block_high:+.3f}]**. Because this range includes zero, the observed reduction is not convincing evidence of a gain. The calculation uses 500 paired six-month block draws; it does not adjust for choosing among models or features.","",
           "### What did selecting the inputs tell us?","",
           "Recursive feature elimination (RFE) keeps ten of the 43 inputs before each test period. For grouped forecasts, selection and fitting are performed separately for each of three currency groups.","",
           "- **Link to the Chinese yuan kept:** the pooled ten-input model retained the measure of how closely currencies move with the Chinese yuan (CNY) in all three rounds, alongside six existing FX/macroeconomic inputs: annual FX change, policy-rate differential, USD credit stock/growth, USD NEER change and FX volatility.",
           "- **Policy events not chosen:** no dated policy-announcement field entered a pooled or cluster RFE refit subset. Limited coverage may be one reason. This does not reject their economic role, but their forecasting value remains unproven.","",
           "**Noise check:** small random changes to numeric inputs at 10% of their training variation raised mean error by less than 0.1% in each of the original-input, all-43 and pooled-RFE models over ten seeds. The models stayed fixed. This does not tell us whether input choices or currency groups survive retraining; flags, targets, masks and dates were preserved.","",
           "### Next step","",
           "Fill gaps in dated policy records, vary publication delays and test windows, and repeat selection with noisy training data before increasing model complexity.","",
           "**Study connection:** this applies the earlier feature-selection approach to the available 43-input policy panel. The earlier study's fixed ten inputs are shared global series; the added policy/correlation descriptors vary across currencies. Its original 35-feature numerical snapshot remains unavailable, so its earlier scores are not reproduced here.","",
           "**Technical details:** preprocessing, currency groups and selection are fitted on past data at each cutoff. Training targets must already be realized; held-out returns are not clipped. The development choice precedes the final testing period. Revised BIS history, assumed lags, retrospective peg exclusions and prior inspection of these periods limit interpretation. No fitted candidate beat both baseline Ridge and zero change in both development folds. Full-43 comparisons add several feature blocks rather than isolating announcement fields. These are pooled row models, not joint neural forecasts.","",
           "Sources and full evidence: [policy audit](../data/currency_policy_audit.md), [CHF/EUR case study](../clustering_chf_eur_case_study.md), [feature-selection code review](../data/nicole_rfe_review_2026-11-17.md), [all 12 model scores](../../reports/forecasting/nicole_adapted_2026-11-17/fold_summary.csv), [manifest](../../reports/forecasting/nicole_adapted_2026-11-17/manifest.json), [detailed uncertainty figure](assets/two_page_results_2026-11-17_uncertainty.svg), [experiment specification](../../config/nicole_adapted_experiment.json). Rebuild: .venv/bin/python scripts/build_two_page_results.py.",""]
    MD.write_text("\n".join(lines))
    inputs=[SOURCE/name for name in ["manifest.json","aggregate_summary.csv","fold_summary.csv","selected_features.csv","noise_aggregate.csv","paired_block_intervals.csv","currency_metrics.csv"]]
    inputs += [ROOT/name for name in ["config/currency_policy_events.json","config/currency_arrangement_events.json","config/forecast_dataset_v2.json","config/forecast_dataset.json","data/processed/forecast_dataset_v2/currency_policy_audit.csv","data/processed/forecast_dataset_v2/manifest.json","reports/clustering/context/chf_eur/monthly.csv"]]
    inputs += [ASSETS/"weekly_progress_2026-11-16_evidence.json"]
    inputs += [ROOT/"config/feature_study_inventory.json",notebook_path]
    evidence={**prior_evidence,"updated_at_utc":datetime.now(timezone.utc).isoformat(),
              "report_focus":"Policy data and clustering interpretation, connected to the feature-selection method",
              "report_sha256":{"markdown":sha(MD),"pdf":sha(PDF)},"builder_sha256":sha(__file__),
              "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in inputs},
              "figures_sha256":{p.name:sha(p) for p in ASSETS.glob(f"{PREFIX}_*.png")}|{p.name:sha(p) for p in ASSETS.glob(f"{PREFIX}_*.svg")},
              "visual_data":{"policy_coverage":coverage,"chf_episode_means":[floor,shock,counter],
                             "fixed_ten_all_shared":True,"fixed_ten_inputs":fixed,
                             "rmse_all_models":aggregate.reset_index().to_dict(orient="records"),"cluster_rfe_vs_baseline":ci.to_dict(),
                             "noise_mean_rmse_increase_percent_at_10pct":noise_changes,"latest_fold_currencies_beating_zero":beats,
                             "consistent_pooled_selections":consistent,"announcement_fields_in_refit_selections":announcement_count},
              "checks":{**prior_evidence.get("checks",{}),"chf_episodes_reconciled_with_monthly_data":True,"visual_validation":"pending"}}
    evidence_path.write_text(json.dumps(evidence,indent=2)+"\n")
    print(MD);print(PDF);print("Four chart pairs and reconciled evidence saved.")


if __name__=="__main__":
    main()

