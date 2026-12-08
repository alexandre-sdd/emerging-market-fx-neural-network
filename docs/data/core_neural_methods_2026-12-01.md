# Core FX forecasting benchmarks and evaluation

## Benchmark definitions

The target is the percentage log change in local currency per US dollar from
origin month `t` to month `t+h`, for `h` equal to 1, 3, or 12. A positive change
denotes depreciation of the local currency. The AR and Taylor benchmarks each
fit one regression per currency and horizon by least squares. The monthly fits
use training targets that have matured by the forecast origin. See the
[forecast dataset guide](forecast_dataset.md) for the target and predictor
definitions.

| Model | Forecast |
| --- | --- |
| No-change random walk | Zero change at every origin and horizon |
| Direct horizon-specific AR benchmark | Intercept plus the trailing `h`-month FX change, with coefficients estimated separately at each horizon |
| Taylor fundamentals proxy | Intercept plus the domestic-minus-US policy rate and inflation differentials and the domestic REER gap |
| Pooled elastic net | One penalized linear model across currencies for each horizon and credit setting, with penalties calibrated before the January 2010 evaluation start |

The direct AR benchmark uses one lag of the same-horizon return, so at three
months it regresses the next three-month change on the preceding three-month
change. The Taylor proxy is a reduced-form forecast regression using available
fundamentals. The predictor set has no output gap. Conventional Taylor
specifications can include an output or unemployment gap as a measure of
economic activity. [Molodtsova and Papell (2012)](https://www.nber.org/papers/w18330)

## Error and direction metrics

Each score uses the actual FX changes from the model's evaluated rows. On
those same rows, the no-change forecast error equals the actual FX change.
The pooled RMSE gives each row equal weight. The mean currency RMSE, MAE, RMSE
ratio and out-of-sample R² give each currency equal weight within its reporting
group. The RMSE ratio divides model RMSE by no-change RMSE. Currency R² is
`100 × (1 − model MSE / no-change MSE)`. A currency with zero no-change MSE
has an undefined ratio and R². The currency win count uses strictly positive
R². The advanced and emerging/developing classifications enter in reporting.

Directional accuracy is the fraction of sign matches among rows whose actual
and predicted moves both exceed `1e-12` in absolute value. The output gives
the scored count, correct count and separate counts of near-zero actuals and
forecasts. A row can enter both near-zero counts. A zero denominator yields
undefined directional accuracy, as for the no-change random walk.

## Clark–West comparisons

For a given currency, model, horizon, credit setting and seed, compute the
adjusted squared-error difference at each month as
`e_RW² − e_model² + (forecast_RW − forecast_model)²`. The zero no-change
forecast simplifies this to `2 × actual × forecast_model`. The statistic
divides the mean of the adjusted differences by its heteroskedasticity and
autocorrelation consistent standard error. Positive values favor the
challenger on the adjusted loss. Compare RMSE directly to interpret predicted
errors without the adjustment. [Clark and West (2007), §§2–5](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf)

The default standard error uses a Bartlett kernel with maximum lag `h − 1`.
The bandwidth reflects mechanical overlap of multi-month returns. Cross
products use actual calendar-month distances, so a gap created by excluding a
peg month preserves the time distance between its neighbors. Centering and
averaging use observed forecasts. A fixed 12-month lag is available as a
sensitivity check for dependence beyond the overlap window. A sample needs
at least `lag + 2` rows for a statistic. Constant adjusted losses have zero
variance and yield an undefined statistic.

Setting all coefficients of either currency OLS model to zero gives the
no-change forecast. Those two specifications include a one-sided nominal
standard normal tail area. Clark and West discuss data-dependent limiting
distributions for recursive multi-step comparisons with multiple added
predictors and under conditional heteroskedasticity, which is relevant to
the Taylor proxy. Treat these tail areas as exploratory reference values.
The elastic net and neural models use the adjusted loss and statistic
descriptively because penalization, specification selection and nonlinear
training change the comparison. All results are conditional on the retained
origins. Searching across currencies, horizons, credit settings and models
adds multiple-comparison uncertainty, and the currency results can be
dependent through shared FX shocks. [Clark and West (2007), §§3–5](https://users.ssc.wisc.edu/~kdwest/publications/2000/Approximately%20Normal%20Tests%20for%20Equal%20Predictive%20Accuracy%20in%20Nested%20Models.pdf)
