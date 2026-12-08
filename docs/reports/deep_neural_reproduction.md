# Deeper network follow-up - 1 December 2026

This is a separate historical development experiment. The original eight-unit
networks, their forecasts and their reports are preserved. Post-2010 results had
already been inspected before this experiment was specified, so they are not a
fresh holdout.

The frozen specification is `config/deep_neural.json`. Shared, currency-embedding
and individual networks each compare a one-layer 16-unit control against a
validation-selected two-layer (16, 8) or three-layer (16, 8, 4) network. The
original one-layer eight-unit results are loaded, never re-estimated here.

## Selection and information boundaries

Training targets mature by December 2007. Validation origins start in January
2008, with target endpoints no later than December 2009. Each candidate is
early-stopped separately for three seeds; their median best epoch becomes its
fixed budget. Refitting all seeds at that budget gives a prediction ensemble.
The deep layout with lower mean currency RMSE ratio on validation is retained;
exact ties prefer fewer layers. The wide control is always retained.

The individual networks share one layout and epoch budget per horizon/credit
setting, selected on supported currencies together. Their weights remain
independent. All six settings are calibrated and their hashes frozen before any
deeper evaluation forecast is generated. Evaluated months are not used to change
the selection. Do not rerun candidate choices based on these results.

Monthly expanding refits use matured targets and training-only medians, means,
scales and target scaling. The original currency/period policy masks and scored
support are reused exactly. Three seeds' predictions are averaged before the
primary score is computed. Extra RMSE is `100 * (mean_i RMSE_model,i/RMSE_RW,i - 1)`;
it is not R-squared. Pooled and group scores are separate outputs.

## Run

From the repository root with project dependencies installed:

```bash
python scripts/run_deep_neural.py --calibrate-all
python scripts/run_deep_neural.py --case 1:0
python scripts/run_deep_neural.py --case 1:1
python scripts/run_deep_neural.py --case 3:0
python scripts/run_deep_neural.py --case 3:1
python scripts/run_deep_neural.py --case 12:0
python scripts/run_deep_neural.py --case 12:1
python scripts/run_deep_neural.py --summarize
MPLBACKEND=Agg python scripts/build_deep_neural_report.py
```

At most two independent case processes were used at once, with numerical thread
pools restricted to one. Calibration and evaluation must remain sequential.
Each case checkpoints every 12 origins and resumes only after verifying payload,
code, configuration and input hashes. Changed fitting code or inputs require a
new output bundle; do not overwrite an existing experiment. Completed cases are
verified and reused. Summary and report steps do not train models.

The current machine uses a temporary package runtime because some environment
files are offloaded. Substitute the following for `python` when needed:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/fx-context-mpl LOKY_MAX_CPU_COUNT=1 \
.venv/bin/python -S -u /private/tmp/fx-runtime-20261130/run.py
```

That temporary runtime is machine-specific and is not an archived project
dependency. The report needs pdfLaTeX at `/Library/TeX/texbin/pdflatex` on this
machine. Dependency definitions remain in the project environment files.

## Outputs and checks

`reports/forecasting/deep_neural_2026-12-01/` contains calibration histories,
selection hashes, per-seed and ensemble predictions, per-origin fit metadata,
final parameter arrays, summary and per-currency metrics, conditional paired
intervals and a hash manifest. The summary verifies exact key/actual agreement
with the original random walk and checks ensemble arithmetic.

The paired intervals resample common 12-month calendar blocks across currencies
for 300 draws. They condition on fitted models and selection; they do not include
retraining or multiple-comparison adjustments. Neural Clark-West statistics are
descriptive only; do not interpret their nominal p-values as formal evidence.

`notebooks/06_deeper_network_results.ipynb` loads cached results without training.
The separate report is `docs/reports/deep_neural_2026-12-01.md`, its adjacent LaTeX
source, and `output/pdf/fx_deep_neural_2026-12-01.pdf`. Seaborn figures and report
evidence hashes are in `docs/reports/assets/`.

Focused verification covers analytic gradients (all layers and embedding), exact
one-layer replay, independent individual banks under clipping, validation
checkpoint restoration, tiny nonlinear-sample learnability, invalid inputs and
post-2009 calibration invariance, plus existing dated-backtest tests. Revised
historical inputs and incomplete real-time information remain limitations.
