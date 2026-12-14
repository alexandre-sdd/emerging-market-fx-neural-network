"""Check keys, actuals, benchmark values and rolling-window support of the forecast export."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

location = Path(sys.argv[1])
forecast = pd.read_parquet(location / "forecasts.parquet")
inputs = pd.read_parquet(location / "live-input-feature-panel.parquet")
key = ["section", "model", "group", "currency", "forecast_origin", "horizon_months", "window", "split"]
assert not forecast.duplicated(key).any()
assert forecast.horizon_months.eq(3).all()
assert (pd.PeriodIndex(forecast.forecast_origin, freq="M") + 3
        == pd.PeriodIndex(forecast.target_month, freq="M")).all()
actuals = forecast.merge(
    inputs.loc[inputs.valid_target, ["currency", "origin", "fx_log_level", "actual_log_change"]],
    left_on=["currency", "forecast_origin"], right_on=["currency", "origin"],
    validate="many_to_one", how="left",
)
assert actuals.actual_log_change_y.notna().all()
np.testing.assert_array_equal(actuals.actual_log_change_x, actuals.actual_log_change_y)
realized = actuals.merge(
    inputs[["currency", "origin", "fx_log_level"]].rename(columns={
        "origin": "target_month", "fx_log_level": "target_fx_log_level",
    }),
    on=["currency", "target_month"], validate="many_to_one", how="left",
)
np.testing.assert_allclose(
    realized.actual_log_change_x, realized.target_fx_log_level - realized.fx_log_level,
    rtol=1e-12, atol=1e-12,
)
np.testing.assert_allclose(
    forecast.actual_scaled_clipped,
    forecast.actual_log_change.clip(lower=forecast.target_clip_low, upper=forecast.target_clip_high)
    / forecast.target_scale, rtol=1e-12, atol=1e-12,
)
np.testing.assert_allclose(
    forecast.forecast_log_change, forecast.forecast_scaled * forecast.target_scale,
    rtol=1e-12, atol=1e-12,
)
assert forecast.random_walk_scaled.eq(0).all()
for split in ("train", "val", "test"):
    mask = forecast.split == split
    assert (forecast.loc[mask, "forecast_origin"] >= forecast.loc[mask, f"{split}_nominal_start"]).all()
    assert (forecast.loc[mask, "forecast_origin"] <= forecast.loc[mask, f"{split}_nominal_end"]).all()
for name, col in (("AR(1)", "ar1_scaled"), ("Taylor (simplified)", "taylor_scaled"),
                  ("Elastic net (pooled)", "elastic_net_scaled")):
    selected = forecast.loc[(forecast.section == "benchmarks") & (forecast.model == name)]
    if not selected.empty:
        np.testing.assert_array_equal(selected[col], selected.forecast_scaled)
print("Rows by section, split, and group")
print(forecast.groupby(["section", "split", "group"]).size().to_string())
print(f"Total rows {len(forecast)}, currencies {forecast.currency.nunique()}, windows {forecast.window.nunique()}")
print(f"Forecast-origin dates {forecast.forecast_origin.min()} to {forecast.forecast_origin.max()}")
print(f"Test-origin dates {forecast.loc[forecast.split.eq('test'), 'forecast_origin'].min()} to "
      f"{forecast.loc[forecast.split.eq('test'), 'forecast_origin'].max()}")
overlap_key = ["section", "model", "group", "currency", "forecast_origin", "horizon_months", "split"]
overlap = forecast.groupby(overlap_key).window.nunique()
print(f"Keys with >1 window when window is suppressed {overlap.gt(1).sum()}")
print("Complete benchmark columns among primary forecasts")
primary = forecast.loc[forecast.section.eq("primary")]
print(primary[["ar1_scaled", "taylor_scaled", "elastic_net_scaled"]].notna().sum().to_string())
print("All forecast keys, source actuals, target transformations, split limits and available benchmark values verified.")
