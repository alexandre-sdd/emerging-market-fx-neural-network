# Research archive and repository guide

Use the [root instructions](../../README.md) for the submitted workflows. The [long project reference](../PROJECT_REFERENCE.md) covers the earlier studies. Run older commands in their own checkout using `python -m pip install -e '.[dev]'` and the appropriate extras. The broad dependencies in [research.txt](../../requirements/research.txt) preserve the earlier editable installation. Historical notes that predate the pinned core requirements use that list when they refer to the old root requirements.

Existing paths matter to manifests, notebook imports and report builders. The source package selects the active files while the research checkout preserves the rest in place. Outputs under `reports/`, `data/`, `output/` and `tmp/` in older notes may require the original local inputs or a new run.

## Where to find each workflow

The following names are relative to [scripts](../../scripts/), [config](../../config/) and [notebooks](../../notebooks/). Script names omit `.py` and configuration names omit `.json`.

| Purpose | Entry points | Settings and notebooks |
| --- | --- | --- |
| Submission | `submission` calls the retained study runners and verification helpers. | [Evidence and controls](../final_submission/REPRODUCTION.md) |
| Canonical panel and core | `process_data`, `run_neural_project`, `analyze_neural_project` | `research_sample`, `neural_project` |
| Annual policy study | `build_us_political_features`, `run_us_politics` | `us_politics`, `clustering_exogenous` for the earlier screen |
| Exploratory three-month study | Only membership reconstruction is retained. | `clustering_handoff`, `3mo_fx_results.ipynb` |
| Historical depth | `run_deep_neural`, `build_deep_neural_report` | `deep_neural`, `06_deeper_network_results.ipynb` |
| Acquisition and exploration | `download_data`, `download_regime_data`, `run_eda`, `run_interactive_eda`, `run_decision_report`, `build_weekly_report_figures` | `regime_sources`, `01_eda.ipynb`, `fx_cleaned.ipynb` |
| Dataset variants and policy masks | `build_forecast_dataset`, `build_currency_policy_dataset` | `forecast_dataset`, `forecast_dataset_v2`, `currency_arrangement_events`, `currency_policy_events` |
| Earlier clustering and routing | `build_clustering_handoff`, `run_cluster_summary`, `run_correlation_summary`, `run_r2kmeans`, `run_r2kmeans_audit`, `run_currency_context`, `analyze_chf_eur_episode` | `r2kmeans_review`, `clustering_handoff`, `clustering_exogenous`, notebooks 02–05 |
| Earlier forecast experiments | `run_nicole_adapted_experiment`, `run_literature_quick_win`, `run_clustering_iteration`, `run_forecast_diagnostics` | `nicole_adapted_experiment`, `literature_quick_win`, `clustering_iteration`, `forecast_diagnostics`, `feature_study_inventory` |
| Historical outputs | `build_clustering_iteration_readout`, `build_literature_readout`, `build_forecast_diagnostics_report`, `build_neural_project_report`, `build_two_page_results`, `review_weekly_results` | [Dated research records](../reports/) |
| Client updates and TA briefings | `build_client_update_2026_12_02`, `build_ta_briefing`, `build_ta_meeting_blend`, `build_ta_revision`, `build_ta_ten_minute`, `ta_briefing_latex`, `ta_briefing_visuals`, `ta_revision_visuals` | [Earlier documents](../reports/) and [source materials](../reports/others/) |

## Preserved records

The [deep review extract](deep_review_2026-12-01.txt) and [first](fx_update_page1.txt) and [second](fx_update_page2.txt) update pages came from `tmp/` unchanged. The old LaTeX build tree is available in Git at `9743179:tmp/latex`. Builders create their own temporary folders. Never copy a local working directory wholesale to make the source handoff.

The [brief](../final_submission/PROJECT_BRIEF.md), [workflow](../final_submission/PROMPTS.md) and handoffs for [integration](../final_submission/PROMPT_1_HANDOFF.md), [owner runs](../final_submission/PROMPT_2_HANDOFF.md), [claim selection](../final_submission/PROMPT_3_HANDOFF.md) and [verification](../final_submission/PROMPT_4_HANDOFF.md) record decisions at different dates. Archived commands and workspace paths are historical evidence. Use the current root guide for execution.
