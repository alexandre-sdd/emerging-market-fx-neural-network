"""Trace the notebook's fixed currency lists to the historical cluster handoff."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fx_forecasting.data.panel import build_feature_panel
from fx_forecasting.models.currency_clustering import _canonical, _fit, _geometry


def main():
    settings = json.loads(Path("config/clustering_handoff.json").read_text())
    notebook = json.loads(Path("notebooks/3mo_fx_results.ipynb").read_text())
    assignments = ast.parse("".join(notebook["cells"][29]["source"])).body
    fixed = next(ast.literal_eval(node.value) for node in assignments
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == "CLUSTERS")

    panel = build_feature_panel()
    currencies = sorted(panel.fx.columns)
    first = pd.Period(settings["fit_start"], "M")
    last = pd.Period(settings["fit_end"], "M")
    prefix = panel.fx.loc[:last, currencies]
    positive = prefix.where(np.isfinite(prefix) & prefix.gt(0))
    returns = (100 * np.log(positive).diff()).loc[first:last]
    assert returns.index.equals(pd.period_range(first, last, freq="M"))
    assert np.isfinite(returns.to_numpy()).all()

    method = "adjusted_average"
    standardized, _, tree = _geometry(returns, method)
    labels, _ = _fit(standardized, method, 3, tree, settings["seed"], initial=True)
    canonical = _canonical(labels, currencies)
    rebuilt = {group: [currency for currency, label in zip(currencies, canonical, strict=True)
                       if label == group] for group in sorted(fixed)}
    matches = rebuilt == fixed
    print(json.dumps({"method": method, "fit_start": str(first), "fit_end": str(last),
                      "monthly_returns": len(returns), "exact_membership_match": matches,
                      "rebuilt": rebuilt, "notebook": fixed}, indent=2))
    if not matches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
