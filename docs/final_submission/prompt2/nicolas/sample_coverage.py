"""Audit the actual evaluation and design-matrix support for the installed study."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_forecasting.data.panel import build_feature_panel
from fx_forecasting.evaluation.context_screen import BASE_FEATURES
from fx_forecasting.evaluation.us_politics_experiments import (
    BASE_FEATURES_NO_CREDIT,
    PoliticsStudy,
    StudySettings,
    interaction_blocks,
)

out = Path(sys.argv[1])
settings = StudySettings.from_json()
study = PoliticsStudy(settings, panel=build_feature_panel())
rows = []
for horizon in settings.horizons:
    for period, start, stop, credit_off, validation in (
        ("development", settings.eval_start, None, False, settings.validation_months),
        ("confirmation", settings.confirmation_start, settings.confirmation_last, True,
         settings.confirmation_validation_months),
    ):
        table = study.table(horizon, credit_off=credit_off)
        eligible = table.loc[table.eligible_input & np.isfinite(table.target)]
        months = eligible.index.get_level_values("period")
        currencies = eligible.index.get_level_values("currency")
        end = pd.Period(stop, "M") if stop else months.max()
        evaluation = (months >= pd.Period(start, "M")) & (months <= end)
        for sample, mask in (
            ("39-currency eligible", evaluation),
            ("34-currency score", evaluation & ~currencies.isin(settings.excluded_currencies)),
        ):
            selected = months[mask]
            rows.append({
                "period": period, "horizon": horizon, "sample": sample, "rows": int(mask.sum()),
                "dates": selected.nunique(), "first_origin": str(selected.min()),
                "last_origin": str(selected.max()), "currencies": currencies[mask].nunique(),
                "eligible_panel_rows": len(eligible), "eligible_panel_currencies": currencies.nunique(),
                "first_eligible_origin": str(months.min()), "last_eligible_origin": str(months.max()),
                "validation_months": validation, "first_refit_train_rows": int((months <= pd.Period(start, "M") - horizon).sum()),
                "last_refit_train_rows": int((months <= pd.Period(f"{end.year}-01", "M") - horizon).sum()),
            })
pd.DataFrame(rows).to_csv(out / "sample_coverage.csv", index=False)

models = []
for credit, base in (("on", BASE_FEATURES), ("off", BASE_FEATURES_NO_CREDIT)):
    for name, features in (
        ("A_existing", base),
        ("Fed stance", (*base, "fed_taylor_gap")),
        *interaction_blocks(base).items(),
    ):
        models.append({"credit": credit, "model": name, "raw_features": len(features),
                       "design_columns": 2 * len(features) + 39,
                       "features": ", ".join(features)})
pd.DataFrame(models).to_csv(out / "model_dimensions.csv", index=False)
