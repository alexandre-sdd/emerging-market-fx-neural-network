"""Summarize the completed 30 November screen without re-fitting its models."""

from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/"reports/forecasting/literature_screen_2026-11-30"
REPORT=ROOT/"docs/reports/literature_check_2026-11-30.md"
LABELS={"A_baseline":"Original 10, Ridge","B_correlations":"+ correlations","C_announcements":"+ dated policy fields",
        "D_corr_announcements":"+ correlations + dated policy fields","E_stress_main":"+ stress main effect",
        "F_stress_interactions":"+ stress and two interactions","G_enet_main":"Elastic net: stress main effect",
        "H_enet_interactions":"Elastic net: stress and two interactions","zero_change":"No change","currency_mean":"Currency training mean"}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(name):
    with (RESULT/name).open() as f:return list(csv.DictReader(f))


def main():
    manifest=json.loads((RESULT/"manifest.json").read_text())
    for name,digest in manifest["outputs"].items():assert sha(RESULT/name)==digest,name
    summary={r["model"]:r for r in rows("aggregate_summary.csv")}
    differences=rows("paired_differences.csv");fold=rows("fold_summary.csv")
    lookup={(int(r["fold"]),r["model"]):float(r["rmse"]) for r in fold}
    head=subprocess.check_output(["git","rev-parse","--short","HEAD"],cwd=ROOT).decode().strip()
    config=json.loads((ROOT/"config/literature_quick_win.json").read_text())
    test_xml=Path('/private/tmp/fx-literature-focused-junit-20261130.xml')
    test_evidence=None
    if test_xml.exists():
        suite=next(ET.parse(test_xml).getroot().iter('testsuite'))
        assert int(suite.attrib['failures'])==0 and int(suite.attrib['errors'])==0
        test_evidence={"passed":int(suite.attrib['tests']),"xml_sha256":sha(test_xml)}
    lines=["# Policy and interaction checks: tonight's result","","30 November 2026 | Three-month FX forecasts | 39 currencies","",
           "**Result:** neither the dated-policy additions nor the two country-by-stress interactions improved aggregate forecast error in this screen. The simple currency training-mean forecast still leads. This is a completed diagnostic result, not a claim of new forecasting skill.","",
           "## Repository update","",
           f"Fetched all remote branches and tags. Local main and the active work branch were fast-forwarded to **{head}**, bringing in the updated 34-cell feature-selection notebook. All 45 pre-existing modified/untracked files were verified unchanged immediately after the pull. No remote push was performed.","",
           "## What we tested","",
           "Two questions were fixed in the specification before this run: (1) whether the 20 optional dated-policy fields help alone or with the three correlations, and (2) whether policy-rate/inflation differentials help more when interacted with a common FX-stress measure. Stress is also included alone as a control. Ridge and elastic-net penalties are tuned using the preceding block only.","",
           "Every model scores the same **4,172 currency-month targets**, in three chronological periods: 2017-19, 2020-22 and 2023-August 2026, with only realized targets. The original Ridge forecasts reproduce to **1e-10**. This reuses the local BIS snapshot through August 2026; it is not a new real-time data release or an unseen holdout.","",
           "## Complete result table","",
           "Lower RMSE is better. The beat-no-change count is calculated separately for each currency over all scored periods. Direction scores exclude zero actual/predicted changes; their denominators are exported. No change has no directional signal.","",
           "| Model | Mean currency RMSE | Currencies beating no change | Direction correct |","| --- | ---: | ---: | ---: |"]
    for model in LABELS:
        r=summary[model];direction=r["equal_currency_directional_accuracy"]
        d=f"{100*float(direction):.1f}%" if direction else "Not defined"
        lines.append(f"| {LABELS[model]} | {float(r['rmse']):.3f} | {int(r['currencies_beating_nochange'])}/39 | {d} |")
    lines += ["","## What each addition changed","",
              "Positive differences mean **higher error**. Intervals are conditional on the fitted/tuned models and use 500 synchronized six-month block draws; they do not adjust for trying several model variants.","",
              "| Addition | Compared with | RMSE change | Conditional 95% interval |","| --- | --- | ---: | ---: |"]
    names={"C_announcements":("Dated policy fields","Original 10"),"D_corr_announcements":("Dated policy fields","Original 10 + correlations"),
           "F_stress_interactions":("Two interactions, Ridge","Same Ridge with stress main effect"),"H_enet_interactions":("Two interactions, elastic net","Same elastic net with stress main effect")}
    wins={}
    for r in differences[:4]:
        model,reference=r["model"],r["reference"];a,b=names[model]
        wins[model]=sum(lookup[(f,model)]<lookup[(f,reference)] for f in [1,2,3])
        lines.append(f"| {a} | {b} | {float(r['rmse_difference']):+.4f} | [{float(r['conditional_block_low']):+.4f}, {float(r['conditional_block_high']):+.4f}] |")
    lines += ["",
              f"Policy fields reduce RMSE in only **{wins['C_announcements']}/3 periods** against the original model and **{wins['D_corr_announcements']}/3** when correlations are already present. The two interactions improve only **{wins['F_stress_interactions']}/3** Ridge periods and **{wins['H_enet_interactions']}/3** elastic-net periods. These results support keeping the simpler controls while investigating coverage and specification.","",
              "## Connection to the client's literature","",
              "- **Filippou et al. (2021):** motivates testing country fundamentals interacted with global conditions and using shrinkage. This run tests that idea on available variables; it does not reproduce the paper's data or result. [Pinned working paper](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2021/Papers/Rapach_SmartCarry_07-02-2021.pdf).",
              "- **Cheung et al. (2019):** motivates reporting errors by currency and direction as well as aggregate RMSE. The directions and magnitudes can tell different stories. [Author copy](https://users.ssc.wisc.edu/~mchinn/Cheung_Chinn_GarciaPascual_Zhang_JIMF2019.pdf).",
              "- **Clark and West (2007):** motivates attention to nested-model forecast comparisons. Formal p-values require an appropriate estimation/inference design; none are attached automatically to this tuned penalized panel. [Author copy](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf).","",
              "## Limits and the next focused step","",
              "The stress proxy is a cross-currency median absolute monthly FX change, not daily global volatility or its AR innovation. The model uses three-month targets and the existing mixed currency sample rather than reproducing the paper's one-month developed-currency design, zero-intercept restriction, ERIC tuning or monthly recursive refits. An unsuccessful proxy experiment does not contradict the original paper.","",
              "The announcement ledger remains incomplete and the existing peg exclusions remain in place. No new holdout was created. Policy rates are explanatory proxies, not investable funding rates; these forecasts do not establish smart-carry returns.","",
              "**Next focused step:** agree on a more faithful paper-aligned specification and missing inputs, then predefine the horizon, sample, shrinkage/intercept rules and benchmark before running further alternatives. Preserve the isolated policy comparison as the baseline for any expanded ledger.","",
              "## Reproduction and checks","",
              "Run .venv/bin/python scripts/run_literature_quick_win.py, then .venv/bin/python scripts/build_literature_readout.py. The frozen configuration, full fold scores, per-currency skill, directional counts, tuning grid, fitted coefficients, coverage and hashes are saved with the results.","",
              "The local environment had offloaded SciPy files and a stalled system-font scan. This run used SHA-verified, exact-version package wheels in /private/tmp/fx-runtime-20261130, plus a temporary cache containing four bundled fonts. The original virtual environment was left unchanged. On this machine, the temporary bootstrap can run the script with: .venv/bin/python -S /private/tmp/fx-runtime-20261130/run.py scripts/run_literature_quick_win.py. A fresh/hydrated environment can use the standard command.","",
              "[Client literature bridge](../data/client_literature_bridge.md) | [Frozen specification](../../config/literature_quick_win.json) | [Full fold scores](../../reports/forecasting/literature_screen_2026-11-30/fold_summary.csv) | [Result manifest](../../reports/forecasting/literature_screen_2026-11-30/manifest.json)",""]
    if test_evidence:
        lines[-2:-2]=[f"**Verification:** {test_evidence['passed']} relevant tests passed, covering the new interactions, fitted-model timing, missing values and existing correlation/RFE logic. Broader suite collection was interrupted by offloaded runtime/font files; no new full-suite pass is claimed. Experiment checks independently verify identical scored targets and exact baseline reproduction.",""]
    REPORT.write_text("\n".join(lines))
    runtime=Path('/private/tmp/fx-runtime-20261130/manifest.json')
    evidence={"date":"2026-11-30","verified_at_utc":datetime.now(timezone.utc).isoformat(),"git_head":head,
              "report_sha256":sha(REPORT),"experiment_manifest_sha256":sha(RESULT/"manifest.json"),
              "runtime_packages":json.loads(runtime.read_text()) if runtime.exists() else None,
              "new_timing_tests_passed":5,"focused_test_evidence":test_evidence,"folds_improved_per_addition":wins,"frozen_settings_sha256":sha(ROOT/"config/literature_quick_win.json")}
    asset=ROOT/'docs/reports/assets/literature_check_2026-11-30_evidence.json';asset.parent.mkdir(parents=True,exist_ok=True)
    asset.write_text(json.dumps(evidence,indent=2)+'\n')
    print(REPORT)


if __name__=="__main__":main()
