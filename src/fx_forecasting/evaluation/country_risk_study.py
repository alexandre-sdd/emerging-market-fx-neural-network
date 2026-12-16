"""Does a country's own geopolitical risk help forecast its currency?

Adds the three inputs of `features.country_risk` to the pooled Ridge
reference model and scores the change in out-of-sample R2 against the random
walk, with the backtest (`context_expanding`), metrics
(`forecast_comparison`) and evaluation settings of the US politics study.
Decision rule and checks: docs/country_risk/protocol.md.
"""

from __future__ import annotations

# Standard library imports
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd
from scipy import stats

# Local application imports
from fx_forecasting.config import PROJECT_ROOT
from fx_forecasting.data.panel import build_feature_panel
from fx_forecasting.evaluation.context_expanding import run_expanding_screen
from fx_forecasting.evaluation.context_screen import BASE_FEATURES, make_context_screen_table
from fx_forecasting.evaluation.forecast_comparison import compare_models, forecasts_to_wide, placebo_pvalue
from fx_forecasting.evaluation.us_politics_experiments import (
    BASE_FEATURES_NO_CREDIT, BASELINE, EMDE_GROUP, MANDATORY_NO_CREDIT, SAMPLE_CONFIG, StudySettings)
from fx_forecasting.features.country_risk import (
    COUNTRY_RISK_FEATURES, WORLD, build_country_risk_features, load_country_risk_settings, load_currency_risk,
    standardised_risk)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "country_risk"
MODEL = "country risk"
LATER, EARLY = "2010-2026", "2004-2009"


def reassign_countries(risk: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Placebo: give each covered currency another country's whole history.

    Parameters
    ----------
    risk : pd.DataFrame
        Output of `load_currency_risk`.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Same columns; no currency keeps its own series, WORLD is unchanged.
    """
    currencies = [c for c in risk.columns if c != WORLD]
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(currencies))
        if (order != np.arange(len(currencies))).all():
            break
    out = risk.copy()
    out[currencies] = risk[[currencies[i] for i in order]].to_numpy()
    return out


class CountryRiskStudy:
    """
    Feature panel, country risk and the matched forecasts of both models.

    Parameters
    ----------
    settings : dict | None
        config/country_risk.json when None.
    """

    model = MODEL
    inputs = COUNTRY_RISK_FEATURES

    def __init__(self, settings: dict | None = None):
        self.settings = settings or load_country_risk_settings()
        self.evaluation = StudySettings.from_json()
        self.panel = build_feature_panel()
        self.risk = load_currency_risk(self.settings)
        self.covered = [c for c in self.risk.columns if c != WORLD]
        groups = {c["currency"]: c["group"] for c in json.loads(SAMPLE_CONFIG.read_text())["currencies"]}
        self.emerging = {c for c, group in groups.items() if group == EMDE_GROUP}
        self.currencies = set(groups)

    def table(self, horizon: int, *, risk: pd.DataFrame | None = None, early: bool = False,
              lagged: bool = True) -> pd.DataFrame:
        """
        Screen table with the country-risk inputs.

        Parameters
        ----------
        horizon : int
            Target horizon in months.
        risk : pd.DataFrame | None
            Replacement risk series (placebo); the real ones when None.
        early : bool
            2004-2009 eligibility rule (no dollar credit needed).
        lagged : bool
            False removes the publication lag (diagnostic only).

        Returns
        -------
        pd.DataFrame
            Rows (period, currency) with inputs, target and eligible_input.
        """
        inputs = build_country_risk_features(self.risk if risk is None else risk, self.panel.local.index,
                                             self.settings["features"], lagged=lagged)
        nothing = pd.DataFrame(index=self.panel.global_features.index)
        table = make_context_screen_table(self.panel, inputs, nothing, horizon=horizon)
        if early:
            table["eligible_input"] = np.isfinite(table[MANDATORY_NO_CREDIT].to_numpy(float)).all(axis=1)
        return table

    def forecast(self, table: pd.DataFrame, horizon: int, *, early: bool = False, wide_grid: bool = True,
                 inputs: tuple[str, ...] | None = None, baseline: bool = True) -> tuple:
        """
        Yearly expanding-window forecasts of the reference and larger model.

        Parameters
        ----------
        table : pd.DataFrame
            Output of `table`.
        horizon : int
            Horizon in months.
        early : bool
            2004-2009 settings instead of 2010-2026.
        wide_grid : bool
            Wide (protocol) or original penalty grid.
        inputs : tuple[str, ...] | None
            Inputs added to the reference model; the study's own when None.
        baseline : bool
            False skips the reference model (it is the same in every draw).

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Wide forecasts and refit coefficients.
        """
        e = self.evaluation
        base = BASE_FEATURES_NO_CREDIT if early else BASE_FEATURES
        models = {self.model: (*base, *(inputs or self.inputs))}
        if baseline:
            models = {BASELINE: base, **models}
        forecasts, coefs = run_expanding_screen(
            table, models, horizon, eval_start=e.confirmation_start if early else e.eval_start,
            refit_every=e.refit_every,
            val_months=e.confirmation_validation_months if early else e.validation_months,
            l2_grid=e.wide_grid if wide_grid else e.original_grid)
        return forecasts_to_wide(forecasts), coefs

    def score(self, wide: pd.DataFrame, horizon: int, *, early: bool = False, sample: str = "34 currencies",
              drop: tuple[str, ...] = ()) -> dict:
        """
        Score the larger model on one currency sample.

        Parameters
        ----------
        wide : pd.DataFrame
            Wide forecasts with both models.
        horizon : int
            Horizon in months.
        early : bool
            Stop at the last 2004-2009 origin.
        sample : str
            "34 currencies" (main), "39 currencies", "covered", "emerging"
            or "advanced" (the last three within the 34).
        drop : tuple[str, ...]
            Extra currencies to leave out.

        Returns
        -------
        dict
            See `forecast_comparison.compare_models`.
        """
        high = set(self.evaluation.excluded_currencies)
        exclude = {"34 currencies": high, "39 currencies": set(),
                   "covered": high | (self.currencies - set(self.covered)),
                   "emerging": high | (self.currencies - self.emerging), "advanced": high | self.emerging}[sample]
        return compare_models(wide, self.model, BASELINE, horizon, exclude=exclude | set(drop),
                              last=self.evaluation.confirmation_last if early else None)


_WORKER: dict[str, CountryRiskStudy] = {}


def _init_worker() -> None:
    _WORKER["study"] = CountryRiskStudy()


def _placebo_job(seed: int) -> pd.DataFrame:
    study = _WORKER["study"]
    h = study.evaluation.main_horizon
    return study.forecast(study.table(h, risk=reassign_countries(study.risk, seed)), h, baseline=False)[0]


def _control_job(rho: float, seed: int) -> pd.DataFrame:
    study = _WORKER["study"]
    h = study.evaluation.main_horizon
    table = study.table(h)
    target = table["target"]
    noise = np.random.default_rng(seed).standard_normal(len(table))
    signal = rho * (target - target.mean()) / target.std() + np.sqrt(1 - rho ** 2) * noise
    covered = table.index.get_level_values("currency").isin(study.covered)
    table["synthetic"] = signal.where(covered)
    return study.forecast(table, h, inputs=("synthetic",), baseline=False)[0]


def same_month_link(study: CountryRiskStudy) -> dict:
    """
    Same-month regression of the exchange-rate change on the change in risk.

    Parameters
    ----------
    study : CountryRiskStudy
        Loaded study.

    Returns
    -------
    dict
        Percent depreciation associated with a one-unit rise in standardised
        log risk, its month-clustered standard error, t statistic, p-value and
        sample size. Covered currencies among the 34; currency and month
        fixed effects removed by alternating demeaning. Not a forecast.
    """
    options = study.settings["features"]
    logs = np.log(options["log_offset_percent"] + study.risk[study.covered])
    window = options["normal_window_months"]
    change = logs.diff() / logs.shift(1).rolling(window, min_periods=window).std()
    data = pd.DataFrame({"y": study.panel.local["fx_change_1m"],
                         "x": change.stack().rename_axis(["period", "currency"]).reindex(study.panel.local.index)})
    data = data[~data.index.get_level_values("currency").isin(study.evaluation.excluded_currencies)].dropna()
    for _ in range(200):
        data = data - data.groupby(level="currency").transform("mean")
        data = data - data.groupby(level="period").transform("mean")
    beta = (data.x @ data.y) / (data.x @ data.x)
    month_scores = (data.x * (data.y - beta * data.x)).groupby(level="period").sum()
    se = np.sqrt((month_scores ** 2).sum()) / (data.x @ data.x)
    return {"effect_pct": float(beta), "se": float(se), "t": float(beta / se),
            "p_two_sided": float(2 * stats.norm.sf(abs(beta / se))), "rows": len(data),
            "currencies": int(data.index.get_level_values("currency").nunique())}


def run_country_risk(output_dir: Path = DEFAULT_OUTPUT_DIR, *, workers: int | None = None,
                     draws: int | None = None) -> dict:
    """
    Run the protocol and write every table.

    Parameters
    ----------
    output_dir : Path
        Folder for the CSV and JSON results.
    workers : int | None
        Processes; all cores but one when None.
    draws : int | None
        Placebo draws; the configured number when None (use few for a test).

    Returns
    -------
    dict
        ``verdict``, ``summary``, ``drop_one``, ``coefficients``, ``placebo``
        and ``positive_control``.
    """
    study = CountryRiskStudy()
    main = study.evaluation.main_horizon
    draws = draws or study.settings["placebo_draws"]
    rows, kept, coefficients = [], {}, []
    for early in (False, True):
        period = EARLY if early else LATER
        for horizon in study.evaluation.horizons:
            for grid, wide_grid in (("wide", True), ("original", False)):
                wide, coefs = study.forecast(study.table(horizon, early=early), horizon, early=early,
                                             wide_grid=wide_grid)
                kept[period, horizon, grid] = wide
                coefficients.append(coefs[coefs.feature.isin(COUNTRY_RISK_FEATURES)]
                                    .assign(period=period, horizon=horizon, grid=grid))
                for sample in ("34 currencies", "39 currencies", "covered", "emerging", "advanced"):
                    rows.append({"period": period, "timing": "lagged", "horizon": horizon, "grid": grid,
                                 "sample": sample, **study.score(wide, horizon, early=early, sample=sample)})
        wide, _ = study.forecast(study.table(main, early=early, lagged=False), main, early=early)
        rows.append({"period": period, "timing": "no lag", "horizon": main, "grid": "wide",
                     "sample": "34 currencies", **study.score(wide, main, early=early)})
    summary = pd.DataFrame(rows)
    later, earlier = study.score(kept[LATER, main, "wide"], main), study.score(kept[EARLY, main, "wide"], main,
                                                                               early=True)
    scored = sorted(study.currencies - set(study.evaluation.excluded_currencies))
    drop_one = pd.DataFrame([{"dropped": c, "period": p,
                              **study.score(kept[p, main, "wide"], main, early=p == EARLY, drop=(c,))}
                             for p in (LATER, EARLY) for c in scored])

    control = study.settings["positive_control"]
    jobs = [(rho, seed) for rho in control["correlations"] for seed in range(control["seeds"])]
    base = kept[LATER, main, "wide"][["origin", "currency", BASELINE]]
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1), initializer=_init_worker,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        placebo = pd.DataFrame([{"seed": seed, **study.score(w.merge(base, on=["origin", "currency"]), main)}
                                for seed, w in enumerate(pool.map(_placebo_job, range(draws), chunksize=4))])
        power = pd.DataFrame([{"rho": rho, "true_r2_pct": 100 * rho ** 2, "seed": seed,
                               **study.score(w.merge(base, on=["origin", "currency"]), main)}
                              for (rho, seed), w in zip(jobs, pool.map(_control_job, *zip(*jobs)))])
    placebo_p = placebo_pvalue(later["gain_pp"], placebo.gain_pp)
    alpha = study.evaluation.significance_level
    checks = {"later_gain_positive_and_significant": later["gain_pp"] > 0 and later["cw_p"] < alpha,
              "early_gain_positive": earlier["gain_pp"] > 0, "placebo_below_alpha": placebo_p < alpha}
    verdict = {"verdict": "USEFUL" if all(checks.values()) else "NOT USEFUL", "checks": checks,
               "gain_2010_2026_pp": later["gain_pp"], "cw_p_2010_2026": later["cw_p"], "placebo_p": placebo_p,
               "gain_2004_2009_pp": earlier["gain_pp"], "cw_p_2004_2009": earlier["cw_p"],
               "same_month_link": same_month_link(study)}
    tables = {"summary": summary, "drop_one": drop_one, "coefficients": pd.concat(coefficients, ignore_index=True),
              "placebo": placebo, "positive_control": power}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(Path(output_dir) / f"{name}.csv", index=False)
    (Path(output_dir) / "verdict.json").write_text(json.dumps(verdict, indent=2, default=bool) + "\n")
    return {"verdict": verdict, **tables}
