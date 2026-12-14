# Nicole’s three-month FX forecasts

> Historical record. Local paths, logs and commands describe the original run. Use the [current workflow](../../REPRODUCTION.md) for a new checkout.

December 8, 2026. Revision `27149c1e63d236a13f614b2eccb94692b57ba5e3`. Notebook blob `a7acdbec541f92816e0e74fc910d34bd33154340`. The lane uses a Git archive, its own virtual environment, Jupyter kernels and output directories. The original notebook and evidence files are intact. [Environment](environment.txt) · [Workspace](workspace.txt)

## Data and model overview

| Step | Inputs and dimensions | Output |
| --- | --- | --- |
| Construct the currency-month panel | 39 currencies, monthly end-of-period local currency units per USD from BIS. The local ingestion covers January 1994–August 2026. The notebook blanks the configured peg intervals, constructs features from BIS and live external series, and considers forecast origins from January 2000. | One vector per eligible currency-month and one realized three-month log FX change, `log(FX[t+3]) − log(FX[t])`. Positive values indicate local currency depreciation. |
| Choose features and assemble rolling samples | Three fixed clusters of 14, 14 and 11 currencies. Coverage for each feature is checked over all valid origins for each currency. Features below 60% coverage are represented as zeros, and missing values in the retained features determine eligibility. The primary cluster fits use 15 selected features each, including market moves, trade, uncertainty, FX volatility, inflation, rates or debt depending on cluster. | Eight windows labeled 2000–2019 through 2007–2026. Each window takes the rounded first 80% of observed-calendar months for training and next 10% for validation, with a three-month gap at the end of each, then the last 10% for testing. Requires 100/12/12 eligible currency-months respectively. For window 2000–2019, nominal splits are Jan 2000–Sep 2015, Jan 2016–Sep 2017, and Jan 2018–Dec 2019. |
| Fit and score | Within each window and currency, predictor clipping (training 1st/99th percentiles), standardization, and target clipping and scaling use the training portion. Each clustered fit receives a tabular matrix of pooled currency-months by 15 features. | One predicted change per row. The scored target is clipped to the training bounds and divided by the standard deviation of the clipped training targets. The random walk predicts zero on this scale. |
| Models | Ridge uses alpha 10. Five ReLU/dropout MLPs have widths 8, 16–8, 16–8–4, 32–16–8 and 16–8–4 with stronger regularization. For the latter, dropout is 0.4, weight decay 0.03 and input noise SD 0.15. These values are 0.3, 0.01 and 0.1 for the first four. The main MLPs use one seed (0), Adam (learning rate 0.001), Huber loss (delta 1), batch 32, at most 100 epochs and patience 6. XGBoost uses two histogram tree setups of depths 3 and 2, at most 500 and 800 trees, with early stopping and seed 0. Neural and tree early stopping use the final 15% of sorted training **rows** and a gap of three times the number of currencies in the fit. | Separate fits for each cluster/window. The alternate group 3 fits group 2’s same 11 currencies with a different 15-feature list. Cell 47 omits those fits from the all-currency headline. Cell 49 fits a one-feature AR(1) by currency, a pooled two-feature simplified Taylor rule, and a pooled elastic net using the union of the three lists, with four time-series CV folds. |

Exact model settings, feature lists and split logic sit in the checked notebook. [Notebook](../../../../notebooks/3mo_fx_results.ipynb)

## Source snapshots and access

The local BIS Parquets and all five raw BIS CSVs matched their ingestion manifest by hash. [BIS hash verification](bis-manifest-check.txt) The manifest dates ingestion to October 8, 2026 at 05:10 UTC and records the five public bulk exports `WS_XRU`, `WS_EER`, `WS_CBPOL`, `WS_LONG_CPI` and `WS_GLI`. The local candidate BIS snapshot is plausible for the saved run because the printed trade diagnostics end in August 2026. Nicole’s environment does not record its BIS file hashes, so equality to that run is unverified. Sharing terms for the composite data have yet to be checked. The source bytes and generated external-feature panel remain local. The live export captured a derived panel of 15,288 currency-months by 118 feature columns before feature selection, with 12,163 valid targets from January 2000 onward. The uncapped panel SHA-256 is `1078dd7fadb1a958082ec35afba3a762601611abbb2dc34e00723717720de2b6`. The thread-limited run panel SHA-256 is `5cf103e787910c982b34c73433a7b7c747d3620a9ecae484a60780008729ba8a`. Both have identical actuals, feature coverage, and dimensions. Numerical differences above 1e−12 occur in EEM returns and stock-relative predictors plus their transformations, and are about 1.5e−6 or smaller. [Live panel comparison](live-panel-comparison.txt)

| Source and cells | Inputs used | Snapshot status |
| --- | --- | --- |
| Local BIS and sample configuration, 3–4 | `observations.parquet` 170,722 rows, SHA-256 `91b8d8bb6f246ace06ad1504aa975dfa11ea3faab3a58ee237b1fd452be2f45e`. `series.parquet` 445 rows, SHA-256 `12ed11c5b0a5221ecff56becccdab3bb36ec5eb140da57089f9e33b9a9f9d0c2`. `config/research_sample.json` SHA-256 `c95c0e36bc410074acd292b5ffcfd226fce47aaec26c646839d83865e9bed7b2`. | Dated local snapshot. The ingestion manifest SHA-256 is `2800fe7deff7a724c3ab1e7ecb091fed444928a4cec52ce98bd4155b0c698034`. |
| Yahoo Finance via `yfinance`, 6 and 8 | Daily auto-adjusted closes from December 1, 1999, sampled at month-end. `CL=F`, `HG=F`, `^VIX`, `DX-Y.NYB`, `^GSPC`, `^TNX`, `GC=F`, `EEM`, `000001.SS`. Country ETF tickers `EWC`, `EWA`, `EWW`, `EWZ`, `EWD`, `EWT`, `EWM`, `EWS`, `EZA`, `ECH`, `EIS`, `TUR`, `EPU`, `EIDO`, `INDA`, `ARGT` and Shanghai index. | Live public data request. Historical provider response, retrieval date and adjustment vintage are unidentified. |
| FRED CSV, 6–8 and 19 | OECD exports/imports `XTEXVA01{cc}M667S` and `XTIMVA01{cc}M667S`, with US fallbacks `BOPTEXP` and `BOPTIMP`. `CPIAUCSL`, `FEDFUNDS`, `USEPUINDXM`, `EPUMONETARY`. Reserves `TRESEG{iso}M052N` then `TRESEG{iso}M194N`. Trade/reserves use two-month delays, US CPI/rate/uncertainty inputs are used with notebook-defined one-month delays. | Live public requests. Historical responses, chosen fallbacks and FRED vintages have no saved files or hashes. |
| Iacoviello GPR workbook, 7 | `data_gpr_export.xls` from `matteoiacoviello.com/gpr_files`. Monthly `GPR` log level lagged by one month. The cell requests the file twice. | Live public workbook. Historical file date/hash unidentified. |
| World Bank API, 20 and 23 | 1995–2026 query, annual external debt `DT.DOD.DECT.GN.ZS`, fiscal balance `GC.NLD.TOTL.GD.ZS`, terms of trade `TT.PRI.MRCH.XD.WD`, broad-money growth `FM.LBL.BMNY.ZG`, debt service `DT.TDS.DECT.EX.ZS`. The notebook delays input two years. The fresh external-debt API response reported a November 11, 2026 update. | Live public API. Historical response and revisions unidentified. |

## Choice chronology

- **Clusters.** Hard-coded membership in cells 29 and 41 exactly matches all 39 entries and their order in the upstream `adjusted_average:k3` artifact. It used January 2011–December 2019 and froze the memberships. Those months overlap validation and test in the first window, and the overlap extends into later windows’ early evaluation months. The clustering step used information from these dates before the notebook’s rolling evaluation. [Membership check](cluster-provenance.txt) · [Independent reconstruction](cluster-provenance.json)
- **Features.** Cell 39 executes RFECV on eligible training origins from the first window only. The saved run reports 31 currencies in that calculation and 38 candidates. It uses a 60-tree random forest of depth 5, minimum leaf 40, feature fraction 0.5, seeds 0/1/2, four time-ordered folds and the row gap. Cell 41 uses fixed top-15 lists in every window. They match the first 15 rows of each cluster’s saved ranking, ordered by seed count then mean importance. In cluster 1 the bottom five of the 15 appeared in two seeds. Two own-trade features in cluster 0 use the 2-month EWMA in the final table where RFECV used a 3-month EWMA. The alternate group 3 list is labeled training-only and follows the first-window training exploration in cell 37, with five higher-ranked rows skipped. The rule for those omissions is absent from the notebook. Presence/eligibility in cells 28, 39 and 41 uses coverage over all valid origins, including later periods. Per-window clipping and scaling use the training masks. The uncapped live RFECV ranks overlap 13, 14 and 15 of the 15 retained features, while Cell 41 uses the original retained lists. [RFECV comparison](rfecv-evidence.txt)
- **Model settings.** The code in cell 45 describes models as “from before,” “current best,” and “new.” Earlier saved execution counts are nonsequential, and the earlier December intake write-up (page 4) says feature/model choices followed inspection of earlier results. The code identifies how early stopping and elastic-net CV work within a window. The external experiment history and exact dates used to choose the eight model configurations need Nicole’s confirmation.

## Environment and commands

The host was macOS 26.6.2 arm64, 12 visible logical CPUs. The saved notebook metadata records Python 3.12.10. Fresh kernels here used Anaconda Python 3.13.5 through an isolated venv with system site packages. The local pure-Python `xlrd` 2.0.2 distribution came from the prior isolated integration environment. Main library versions were PyTorch 2.14.1, XGBoost 3.1.2, scikit-learn 1.6.1, pandas 2.2.3, NumPy 1.26.4, SciPy 1.15.3, statsmodels 0.14.4, yfinance 0.2.66, PyArrow 19.0.0, ipykernel 6.29.5, nbclient 0.10.2 and nbformat 5.10.4. [Full environment](environment.txt)

```sh
OUT="$PWD/docs/final_submission/prompt2/nicole"
W=$(cat "$OUT/workspace.txt")
git archive 27149c1 | tar -xf - -C "$W/checkout"
cp -p data/ingested/{observations.parquet,series.parquet,manifest.json} "$W/checkout/data/ingested/"
/opt/anaconda3/bin/python -m venv --system-site-packages "$W/venv"
cp -R /private/tmp/fx-integration-f38ef75/venv/lib/python3.14/site-packages/{xlrd,xlrd-2.0.2.dist-info} "$W/venv/lib/python3.13/site-packages/"
"$W/venv/bin/python" -m ipykernel install --prefix "$W/venv" --name python3
"$W/venv/bin/python" -m pip list --format=freeze
FX_ROOT="$W/checkout" XDG_CACHE_HOME="$W/cache" XDG_CONFIG_HOME="$W/config" \
JUPYTER_CONFIG_DIR="$W/jupyter" JUPYTER_RUNTIME_DIR="$W/runtime" \
JUPYTER_PATH="$W/venv/share/jupyter" IPYTHONDIR="$W/ipython" MPLCONFIGDIR="$W/mpl" \
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -p "$W/venv/bin/python" \
"$W/run_notebook.py" "$W/checkout" "$W/executed-tcp.ipynb"
sh "$OUT/execute-lane.sh"
FX_ROOT="$W/checkout" XDG_CACHE_HOME="$W/cache" XDG_CONFIG_HOME="$W/config" \
JUPYTER_CONFIG_DIR="$W/jupyter" JUPYTER_RUNTIME_DIR="$W/runtime" \
JUPYTER_PATH="$W/venv/share/jupyter" IPYTHONDIR="$W/ipython" MPLCONFIGDIR="$W/mpl" \
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 \
OMP_WAIT_POLICY=PASSIVE MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
LOKY_MAX_CPU_COUNT=1 /usr/bin/time -p "$W/venv/bin/python" \
"$OUT/notebook_handoff.py" execute "$W/checkout" "$W/thread-limited-run" --export
"$W/venv/bin/python" "$OUT/notebook_handoff.py" rebuild-saved "$W/checkout" "$OUT"
"$W/venv/bin/python" "$OUT/check_export_schema.py" "$OUT/notebook_handoff.py"
```

`FX_ROOT` was explicitly set to the private archive checkout in both kernels. An initial TCP attempt failed before the first cell when the sandbox denied a localhost bind. The IPC retry failed at the ZeroMQ socket bind. The approved TCP commands started two fresh Jupyter kernels. The original ran through cell 43 and died at cell 45, start of XGBoost fits, after 547.27 seconds. The uncapped instrumented run died at the same cell after 445.03 seconds. The process reports show SIGSEGV in OpenMP worker frames, with the XGBoost data matrix call on the main thread and two loaded OpenMP images. A focused PyTorch → Ridge → XGBoost fit showed a native shutdown failure with default settings and succeeded in 12.41 seconds with one-thread caps. The recovery run starts a fresh Jupyter kernel with these process environment settings. The research settings and original cell code are preserved. TCP failure (local `notebook.log`) · IPC failure (local `notebook-ipc.log`) · Original run (local `notebook-escalated.log`) · Uncapped export (local `notebook-export.log`) · [Native crash evidence](openmp-crash-evidence.txt) · Focused test (local `xgb-thread-limited.log`) · Thread-limited run (local `notebook-thread-limited.log`)

## Saved result and validation

Cell 47 refits the models defined in cell 45 and calculates `R² = 1 − Σ(y − ŷ)² / Σy²` on the scored target, for each window, currency, model and split. It takes the median across windows within each currency and then the arithmetic mean across currency medians. Cell 49 performs the corresponding benchmark comparison on its eligible rows. Cells 45 and 49 append test forecasts to `pr_rows` in memory. Cell 47 does not save forecasts, and the committed notebook contains aggregate tables and counts.

The saved validation and test means were reconstructed from the printed per-currency window medians in 0.04 seconds. All 16 recomputed values agree with the stored display at three decimals. The strongest displayed test mean is +0.022 for the stronger-penalty 16–8–4 network, and the audit gives +0.022282051 from the rounded rows. Values displayed as zero can change the strict-positive counts. Train per-currency medians and forecast-level inputs to the saved scores are unavailable in the committed outputs. Status **cached display verification**. Cached comparison (local `saved-headline-display-check.csv`) · Saved per-currency medians (local `saved-currency-window-medians.csv`) · Saved benchmark display (local `saved-benchmark-display.csv`)

The export runner adds capture to cells 28, 47 and 49 in memory only. It writes the actual and predicted change values used by Cell 47, raw actual log change, forecasts in log-change units, target transformations, random walk and training mean, and matched forecasts from the three benchmark models where available. It preserves currency, model, month of origin, horizon, window, group and split. It also keeps target maturity month and the nominal period boundaries. The capture and aggregation helpers passed a small test (342 fabricated rows, repeated months across two windows, eight model aggregates and benchmark joins). [Export runner](notebook_handoff.py) · Schema check (local `export-schema-check.log`)

## Owner follow-up

- Nicole, where are the exact market, FRED, GPR and World Bank snapshots that generated the saved display, and can the group retain them under the provider terms? Please include the two BIS Parquet hashes if available.
- Nicole, which earlier date ranges and runs informed the hard-coded model configurations and the choice of the alternate cluster 2 feature list?
