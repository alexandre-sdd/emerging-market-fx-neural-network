import runpy, tempfile, sys
from pathlib import Path
import pandas as pd
import numpy as np
m = runpy.run_path(sys.argv[1])
tmp = Path(tempfile.mkdtemp())
frames = []
months = pd.period_range("2000-01", periods=9, freq="M")
masks = {k: np.arange(9)//3 == i for i, k in enumerate(("tr", "va", "te"))}
raw = np.arange(-4,5)/10
low,high = np.percentile(raw[masks["tr"]],[1,99])
clipped = np.clip(raw,low,high)
scaled = clipped / clipped[masks["tr"]].std()
for section, names, group in [("primary",m["MODEL_NAMES"],0), ("primary",m["MODEL_NAMES"],3), ("benchmarks",m["BENCHMARK_NAMES"],0)]:
 for model in names:
  for key, split in zip(masks,("train","val","test")):
   for window in ("2000-2019","2001-2020"):
    mask = masks[key]
    m["capture_forecasts"](frames,section,model,group,"AUD",window,split,mask,months,3,masks,raw,scaled[mask],scaled[mask]*0.5,masks["tr"],scaled)
r = m["finalize_forecasts"](frames,tmp)
assert len(r) == 8
assert r.n.eq(1).all()
assert np.allclose(r.mean_test,0.75)
forecast = pd.read_parquet(tmp/"forecasts.parquet")
assert len(forecast)==342
assert forecast.ar1_scaled.notna().all()
assert set(forecast.actual_log_change) == set(raw)
assert forecast[["model","currency","forecast_origin","window","group","split","section"]].duplicated().sum()==0
assert forecast.groupby(["model","group","section","currency","forecast_origin"]).window.nunique().eq(2).all()
assert (pd.PeriodIndex(forecast.forecast_origin, freq="M") + 3 == pd.PeriodIndex(forecast.target_month, freq="M")).all()
print("342 synthetic rows, overlapping windows retained, all 8 headline models scored and benchmark joins verified")
