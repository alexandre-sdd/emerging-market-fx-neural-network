"""Do national elections help forecast a country's currency?

Adds the inputs of `features.elections` to the pooled Ridge reference model
and scores them with the machinery of `country_risk_study`. Decision rule and
checks: docs/elections/protocol.md.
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
from fx_forecasting.evaluation.context_screen import make_context_screen_table
from fx_forecasting.evaluation.country_risk_study import EARLY, LATER, CountryRiskStudy
from fx_forecasting.evaluation.forecast_comparison import placebo_pvalue
from fx_forecasting.evaluation.us_politics_experiments import (
    BASELINE, EMDE_GROUP, MANDATORY_NO_CREDIT, SAMPLE_CONFIG, StudySettings)
from fx_forecasting.features.elections import (
    ELECTION_FEATURES, build_election_features, country_windows, load_election_settings, load_elections)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "elections"
MINIMUM_SHIFT_MONTHS = 6


def shift_calendars(features: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Placebo: move each currency's election inputs by a random number of months.

    Parameters
    ----------
    features : pd.DataFrame
        Output of `build_election_features`.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Same rows. Each calendar wraps around and moves by at least
        MINIMUM_SHIFT_MONTHS in either direction, all inputs together.
    """
    rng = np.random.default_rng(seed)
    out = features.copy()
    for rows in features.groupby(level="currency", sort=True).indices.values():
        shift = int(rng.integers(MINIMUM_SHIFT_MONTHS, len(rows) - MINIMUM_SHIFT_MONTHS + 1))
        out.iloc[rows] = np.roll(features.iloc[rows].to_numpy(), shift, axis=0)
    return out


class ElectionStudy(CountryRiskStudy):
    """
    Feature panel, election inputs and the matched forecasts of both models.

    Parameters
    ----------
    settings : dict | None
        config/elections.json when None.
    """

    model = "elections"
    inputs = ELECTION_FEATURES

    def __init__(self, settings: dict | None = None):
        self.settings = settings or load_election_settings()
        self.evaluation = StudySettings.from_json()
        self.panel = build_feature_panel()
        groups = {c["currency"]: c["group"] for c in json.loads(SAMPLE_CONFIG.read_text())["currencies"]}
        self.emerging = {c for c, group in groups.items() if group == EMDE_GROUP}
        self.currencies = set(groups)
        self.covered = sorted(groups)
        self.elections = load_elections(self.settings)
        self.features = build_election_features(self.elections, self.panel.local.index, self.settings, self.emerging)

    def table(self, horizon: int, *, features: pd.DataFrame | None = None, early: bool = False) -> pd.DataFrame:
        """
        Screen table with the election inputs.

        Parameters
        ----------
        horizon : int
            Target horizon in months.
        features : pd.DataFrame | None
            Replacement inputs (placebo); the real ones when None.
        early : bool
            2004-2009 eligibility rule (no dollar credit needed).

        Returns
        -------
        pd.DataFrame
            Rows (period, currency) with inputs, target and eligible_input.
        """
        nothing = pd.DataFrame(index=self.panel.global_features.index)
        table = make_context_screen_table(self.panel, self.features if features is None else features, nothing,
                                          horizon=horizon)
        if early:
            table["eligible_input"] = np.isfinite(table[MANDATORY_NO_CREDIT].to_numpy(float)).all(axis=1)
        return table


_WORKER: dict[str, ElectionStudy] = {}


def _init_worker() -> None:
    _WORKER["study"] = ElectionStudy()


def _placebo_job(seed: int) -> pd.DataFrame:
    study = _WORKER["study"]
    h = study.evaluation.main_horizon
    return study.forecast(study.table(h, features=shift_calendars(study.features, seed)), h, baseline=False)[0]


def _power_job(effect: float, seed: int) -> dict:
    study = _WORKER["study"]
    h = study.evaluation.main_horizon
    features = shift_calendars(study.features, 10_000 + seed)
    table = study.table(h, features=features)
    # effect/3 in each of the 3 months after the vote, summed over the target months t+1 ... t+h
    recent = features["election_recent"].unstack("currency")
    added = sum(recent.shift(-k).fillna(0.0) for k in range(h)) * effect / 3
    table["target"] = table["target"] + added.stack().rename_axis(table.index.names).reindex(table.index)
    wide, _ = study.forecast(table, h)
    return {"effect_pct": effect, "seed": seed, **study.score(wide, h)}


def average_around_elections(study: ElectionStudy) -> pd.DataFrame:
    """
    In-sample average monthly exchange-rate change around elections.

    Parameters
    ----------
    study : ElectionStudy
        Loaded study.

    Returns
    -------
    pd.DataFrame
        Percent depreciation per month in each window, for emerging and
        advanced currencies (34 currencies), relative to other months, with
        currency and month fixed effects and month-clustered errors. Uses
        held dates, so it describes the past and is not a forecast.
    """
    index = study.panel.local.index
    months = index.get_level_values("period").unique().sort_values()
    held = study.elections.assign(scheduled=study.elections.held)
    before, _ = country_windows(held, months, {"soon_months": 3, "recent_months": 1})
    _, during = country_windows(held, months, {"soon_months": 1, "recent_months": 1})
    after = during.shift(1, fill_value=0.0) + during.shift(2, fill_value=0.0) + during.shift(3, fill_value=0.0)
    emerging = index.get_level_values("currency").isin(study.emerging)
    data = pd.DataFrame({"y": study.panel.local["fx_change_1m"]})
    for name, table in (("1-3 months before", before), ("election month", during),
                        ("1-3 months after", after.clip(upper=1.0))):
        wide = pd.DataFrame({c: table[m].mean(axis=1) if m else 0.0 for c, m in study.settings["countries"].items()},
                            index=months)
        value = wide.stack().rename_axis(index.names).reindex(index)
        data[f"emerging|{name}"], data[f"advanced|{name}"] = value * emerging, value * ~emerging
    data = data[~index.get_level_values("currency").isin(study.evaluation.excluded_currencies)].dropna()
    for _ in range(200):
        data = data - data.groupby(level="currency").transform("mean")
        data = data - data.groupby(level="period").transform("mean")
    x, y = data.drop(columns="y"), data["y"]
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ (x.T @ y).to_numpy()
    scores = x.mul(y - x.to_numpy() @ beta, axis=0).groupby(level="period").sum().to_numpy()
    se = np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))
    group, window = zip(*(name.split("|") for name in x.columns))
    return pd.DataFrame({"group": group, "window": window, "pct_per_month": beta, "se": se,
                         "p_two_sided": 2 * stats.norm.sf(np.abs(beta / se)), "rows": len(data)})


def _two_way_effect(y: pd.DataFrame, x: pd.DataFrame) -> tuple[float, float]:
    """Slope of y on x (months x currencies) with currency and month effects, and its month-clustered p-value."""
    data = pd.DataFrame({"y": y.stack(), "x": x.stack()}).dropna().rename_axis(["period", "currency"])
    for _ in range(100):
        data = data - data.groupby(level="currency").transform("mean")
        data = data - data.groupby(level="period").transform("mean")
    beta = (data.x @ data.y) / (data.x @ data.x)
    scores = (data.x * (data.y - beta * data.x)).groupby(level="period").sum()
    return float(beta), float(2 * stats.norm.sf(abs(beta) * (data.x @ data.x) / np.sqrt((scores ** 2).sum())))


def election_month_checks(study: ElectionStudy, draws: int = 500) -> pd.DataFrame:
    """
    Stress tests of the election-month move in emerging currencies.

    Added after the first run showed that move: exploratory, not part of the
    protocol and not a forecast.

    Parameters
    ----------
    study : ElectionStudy
        Loaded study.
    draws : int
        Calendar shifts for the placebo row.

    Returns
    -------
    pd.DataFrame
        Percent change in the election month, p-value and number of votes
        for each sub-period or variant (34 currencies in the sample).
    """
    months = study.panel.local.index.get_level_values("period").unique().sort_values()
    y = study.panel.local["fx_change_1m"].unstack("currency")
    y = y[[c for c in y if c not in study.evaluation.excluded_currencies]]

    def votes(elections: pd.DataFrame) -> pd.DataFrame:
        _, held = country_windows(elections, months, {"soon_months": 1, "recent_months": 1})
        return pd.DataFrame({c: held[study.settings["countries"][c]].mean(axis=1)
                             if c in study.emerging and study.settings["countries"][c] else 0.0 for c in y}, index=months)

    x = votes(study.elections)
    on_time = votes(study.elections[study.elections.scheduled == study.elections.held])
    low, high = y.stack().quantile([.01, .99])
    variants = {"all": (y, x), "1994-2009": (y.loc[:"2009"], x.loc[:"2009"]), "2010-2026": (y.loc["2010":], x.loc["2010":]),
                "held on schedule": (y, on_time), "moves capped at 1st/99th percentile": (y.clip(low, high), x),
                **{f"without {c}": (y.drop(columns=c), x.drop(columns=c)) for c in y if x[c].any()}}
    rows = [{"variant": name, "n_votes": int((b.where(a.notna()) > 0).sum().sum()),
             **dict(zip(("pct", "p_two_sided"), _two_way_effect(a, b)))} for name, (a, b) in variants.items()]
    rng = np.random.default_rng(0)
    real, shifted = rows[0]["pct"], []
    for _ in range(draws):
        moved = x.apply(lambda c: np.roll(c.to_numpy(), rng.integers(MINIMUM_SHIFT_MONTHS, len(c) - MINIMUM_SHIFT_MONTHS)))
        shifted.append(abs(_two_way_effect(y, moved)[0]))
    rows.append({"variant": "placebo (shifted calendars)", "n_votes": rows[0]["n_votes"], "pct": real,
                 "p_two_sided": placebo_pvalue(abs(real), shifted)})
    return pd.DataFrame(rows)


def run_elections(output_dir: Path = DEFAULT_OUTPUT_DIR, *, workers: int | None = None,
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
        ``verdict``, ``summary``, ``drop_one``, ``coefficients``, ``placebo``,
        ``power``, ``around_elections`` and ``election_month_checks``.
    """
    study = ElectionStudy()
    main = study.evaluation.main_horizon
    draws = draws or study.settings["placebo_draws"]
    executive = build_election_features(load_elections(study.settings, executive_only=True), study.panel.local.index,
                                        study.settings, study.emerging)
    rows, kept, coefficients = [], {}, []
    for early in (False, True):
        period = EARLY if early else LATER
        for horizon in study.evaluation.horizons:
            for grid, wide_grid in (("wide", True), ("original", False)):
                wide, coefs = study.forecast(study.table(horizon, early=early), horizon, early=early,
                                             wide_grid=wide_grid)
                kept[period, horizon, grid] = wide
                coefficients.append(coefs[coefs.feature.isin(ELECTION_FEATURES)]
                                    .assign(period=period, horizon=horizon, grid=grid))
                for sample in ("34 currencies", "39 currencies", "emerging", "advanced"):
                    rows.append({"period": period, "elections": "all", "horizon": horizon, "grid": grid,
                                 "sample": sample, **study.score(wide, horizon, early=early, sample=sample)})
        wide, _ = study.forecast(study.table(main, early=early, features=executive), main, early=early)
        rows.append({"period": period, "elections": "executive only", "horizon": main, "grid": "wide",
                     "sample": "34 currencies", **study.score(wide, main, early=early)})
    later = study.score(kept[LATER, main, "wide"], main)
    earlier = study.score(kept[EARLY, main, "wide"], main, early=True)
    scored = sorted(study.currencies - set(study.evaluation.excluded_currencies))
    drop_one = pd.DataFrame([{"dropped": c, "period": p,
                              **study.score(kept[p, main, "wide"], main, early=p == EARLY, drop=(c,))}
                             for p in (LATER, EARLY) for c in scored])
    base = kept[LATER, main, "wide"][["origin", "currency", BASELINE]]
    options = study.settings["power"]
    jobs = [(effect, seed) for effect in options["effects_pct"] for seed in range(options["draws"])]
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1), initializer=_init_worker,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        placebo = pd.DataFrame([{"seed": seed, **study.score(w.merge(base, on=["origin", "currency"]), main)}
                                for seed, w in enumerate(pool.map(_placebo_job, range(draws), chunksize=4))])
        power = pd.DataFrame(list(pool.map(_power_job, *zip(*jobs))))
    placebo_p = placebo_pvalue(later["gain_pp"], placebo.gain_pp)
    alpha = study.settings["significance_level"]
    checks = {"later_gain_positive_and_significant": later["gain_pp"] > 0 and later["cw_p"] < alpha,
              "early_gain_positive": earlier["gain_pp"] > 0,
              "placebo_below_5pct": placebo_p < study.evaluation.significance_level}
    verdict = {"verdict": "USEFUL" if all(checks.values()) else "NOT USEFUL", "checks": checks,
               "gain_2010_2026_pp": later["gain_pp"], "cw_p_2010_2026": later["cw_p"], "placebo_p": placebo_p,
               "gain_2004_2009_pp": earlier["gain_pp"], "cw_p_2004_2009": earlier["cw_p"]}
    tables = {"summary": pd.DataFrame(rows), "drop_one": drop_one,
              "coefficients": pd.concat(coefficients, ignore_index=True), "placebo": placebo, "power": power,
              "around_elections": average_around_elections(study),
              "election_month_checks": election_month_checks(study)}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(Path(output_dir) / f"{name}.csv", index=False)
    (Path(output_dir) / "verdict.json").write_text(json.dumps(verdict, indent=2, default=bool) + "\n")
    return {"verdict": verdict, **tables}
