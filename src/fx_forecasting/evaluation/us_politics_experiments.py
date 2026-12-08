"""Experiments of the US political / Fed context study.

Each experiment adds one block of US inputs (party control, uncertainty, Fed
stance, following the Fed) to the pooled Ridge reference model ("A_existing",
`context_screen.BASE_FEATURES`) and scores the change in out-of-sample R2
against the random walk. Decision rules were written before each run; see
docs/us_politics/.

Relationship between the pieces:

    StudySettings     constants read from config/us_politics.json
    PoliticsStudy     feature panel + US inputs; builds screen tables and
                      runs expanding-window forecasts (context_expanding)
    shuffle_years, permute_across_currencies, add_noise
                      resampled inputs for placebo and noise checks
    run_frozen_screen, run_robustness, run_fed_confirmation,
    run_fed_following, run_null_diagnostics, run_interactions_timing
                      one function per experiment; each returns its result
                      tables and writes them as CSV/JSON to an output folder
    EXPERIMENTS       name -> experiment function (used by scripts/run_us_politics.py)

Scores come from `forecast_comparison`. Results are development evidence:
the 2010-2026 evaluation months had been inspected before these tests.
"""

from __future__ import annotations

# Standard library imports
import json
import multiprocessing
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd

# Local application imports
from fx_forecasting.config import PROJECT_ROOT
from fx_forecasting.data.panel import LOCAL_FEATURES, OPTIONAL_LOCAL, FeaturePanel, build_feature_panel
from fx_forecasting.evaluation.context_expanding import SOLVER_FALLBACKS, run_expanding_screen
from fx_forecasting.evaluation.context_screen import BASE_FEATURES, make_context_screen_table, run_context_screen
from fx_forecasting.evaluation.forecast_comparison import (
    compare_models, forecasts_to_wide, gain_by_group, holm_adjust, placebo_pvalue, select_rows)
from fx_forecasting.features.us_politics import (
    FED_STANCE, FOLLOW_THE_FED, PARTY_CONTROL, UNCERTAINTY, load_feature_files)

US_POLITICS_CONFIG = PROJECT_ROOT / "config" / "us_politics.json"
FROZEN_SCREEN_CONFIG = PROJECT_ROOT / "config" / "clustering_exogenous.json"
SAMPLE_CONFIG = PROJECT_ROOT / "config" / "research_sample.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "us_politics"

BASELINE = "baseline"
CREDIT_FEATURES = ("usd_credit_log_stock", "usd_credit_yoy")
BASE_FEATURES_NO_CREDIT = tuple(f for f in BASE_FEATURES if f not in CREDIT_FEATURES)
MANDATORY_NO_CREDIT = [f for f in LOCAL_FEATURES if f not in OPTIONAL_LOCAL] + ["usd_neer_change"]
BLOCKS = {
    "party control": PARTY_CONTROL,
    "uncertainty": UNCERTAINTY,
    "Fed stance": FED_STANCE,
    "follow the Fed": FOLLOW_THE_FED,
}
POLITICAL_BLOCKS = {name: BLOCKS[name] for name in ("party control", "uncertainty", "Fed stance")}
ALL_POLITICAL = tuple(c for block in POLITICAL_BLOCKS.values() for c in block)
EMDE_GROUP = "emerging_and_developing"


@dataclass(frozen=True)
class StudySettings:
    """Constants of the study, read from config/us_politics.json (see that file for meanings)."""

    horizons: tuple[int, ...]
    main_horizon: int
    excluded_currencies: tuple[str, ...]
    eval_start: str
    refit_every: int
    validation_months: int
    significance_level: float
    confirmation_start: str
    confirmation_last: str
    confirmation_validation_months: int
    original_grid: tuple[float, ...]
    wide_grid: tuple[float, ...]
    placebo_draws: int
    noise_draws: int
    noise_scale_sd: float
    noise_seed_offset: int
    control_correlations: tuple[float, ...]
    control_seeds: int
    administrations: dict[str, tuple[str, str]]

    @classmethod
    def from_json(cls, path: Path = US_POLITICS_CONFIG) -> "StudySettings":
        """
        Load the settings file.

        Parameters
        ----------
        path : Path
            config/us_politics.json.

        Returns
        -------
        StudySettings
            Parsed settings.
        """
        raw = json.loads(Path(path).read_text())
        evaluation, confirm = raw["evaluation"], raw["confirmation_period"]
        return cls(
            horizons=tuple(evaluation["horizons"]), main_horizon=evaluation["main_horizon"],
            excluded_currencies=tuple(evaluation["excluded_high_inflation"]),
            eval_start=evaluation["eval_start"], refit_every=evaluation["refit_every_months"],
            validation_months=evaluation["validation_months"],
            significance_level=evaluation["significance_level"],
            confirmation_start=confirm["eval_start"], confirmation_last=confirm["last_origin"],
            confirmation_validation_months=confirm["validation_months"],
            original_grid=tuple(raw["penalty_grids"]["original"]), wide_grid=tuple(raw["penalty_grids"]["wide"]),
            placebo_draws=raw["resampling"]["placebo_draws"], noise_draws=raw["resampling"]["noise_draws"],
            noise_scale_sd=raw["resampling"]["noise_scale_sd"],
            noise_seed_offset=raw["resampling"]["noise_seed_offset"],
            control_correlations=tuple(raw["positive_control"]["correlations"]),
            control_seeds=raw["positive_control"]["seeds"],
            administrations={k: tuple(v) for k, v in raw["administrations"].items()},
        )


class PoliticsStudy:
    """
    Feature panel plus US inputs, and the forecasting routine shared by all experiments.

    Parameters
    ----------
    settings : StudySettings
        Study constants.
    lagged : bool
        False loads the no-lag diagnostic inputs.
    panel : FeaturePanel | None
        Canonical feature panel; built from data/ingested when None.
    """

    def __init__(self, settings: StudySettings, *, lagged: bool = True, panel: FeaturePanel | None = None):
        self.settings = settings
        self.lagged = lagged
        self.panel = panel if panel is not None else build_feature_panel()
        self.political, self.follow = load_feature_files(self.panel.global_features.index, self.panel.local.index,
                                                         lagged=lagged)
        groups = {c["currency"]: c["group"] for c in json.loads(SAMPLE_CONFIG.read_text())["currencies"]}
        currencies = self.panel.local.index.get_level_values("currency")
        self.follow["emde"] = (currencies.map(groups) == EMDE_GROUP).astype(float)

    def table(self, horizon: int, *, political: pd.DataFrame | None = None, follow: pd.DataFrame | None = None,
              credit_off: bool = False, interactions: bool = False) -> pd.DataFrame:
        """
        Screen table with every US input joined to the canonical panel.

        Parameters
        ----------
        horizon : int
            Target horizon in months.
        political, follow : pd.DataFrame | None
            Replacement inputs (e.g. placebo versions); the study's own when None.
        credit_off : bool
            Drop the dollar-credit inputs from the eligibility rule (for the
            2004-2009 confirmation, before credit data start).
        interactions : bool
            Add block x EMDE, x rate_diff and Fed x follow_beta products.

        Returns
        -------
        pd.DataFrame
            Rows (period, currency) with inputs, ``target`` and ``eligible_input``.
            Unused columns never affect a model, which uses only its own inputs.
        """
        table = make_context_screen_table(self.panel, self.follow if follow is None else follow,
                                          self.political if political is None else political, horizon=horizon)
        if credit_off:
            table["eligible_input"] = np.isfinite(table[MANDATORY_NO_CREDIT].to_numpy(float)).all(axis=1)
        if interactions:
            add_interactions(table)
        return table

    def forecast(self, table: pd.DataFrame, models: dict[str, tuple[str, ...]], horizon: int, *,
                 wide_grid: bool = False, confirmation: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Expanding-window forecasts of several models.

        Parameters
        ----------
        table : pd.DataFrame
            Output of `table`.
        models : dict[str, tuple[str, ...]]
            Model name -> inputs.
        horizon : int
            Forecast horizon in months.
        wide_grid : bool
            Use the wide penalty grid instead of the original one.
        confirmation : bool
            Start refits in the confirmation period with its shorter
            validation window (rows after it are kept; filter when scoring).

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Wide forecasts (`forecasts_to_wide`) and refit coefficients.
        """
        s = self.settings
        forecasts, coefs = run_expanding_screen(
            table, models, horizon,
            eval_start=s.confirmation_start if confirmation else s.eval_start,
            refit_every=s.refit_every,
            val_months=s.confirmation_validation_months if confirmation else s.validation_months,
            l2_grid=s.wide_grid if wide_grid else s.original_grid)
        return forecasts_to_wide(forecasts), coefs

    def compare(self, wide: pd.DataFrame, model: str, horizon: int, *, all_currencies: bool = False,
                first: str | None = None, last: str | None = None) -> dict:
        """
        `compare_models` against the baseline column on the study's main sample.

        Parameters
        ----------
        wide : pd.DataFrame
            Wide forecasts with a ``baseline`` column.
        model : str
            Model column.
        horizon : int
            Forecast horizon.
        all_currencies : bool
            Keep the high-inflation currencies (39 instead of 34).
        first, last : str | None
            Origin window.

        Returns
        -------
        dict
            See `compare_models`.
        """
        exclude = () if all_currencies else self.settings.excluded_currencies
        return compare_models(wide, model, BASELINE, horizon, exclude=exclude, first=first, last=last)


def add_interactions(table: pd.DataFrame) -> pd.DataFrame:
    """
    Add interaction inputs in place (raw products; the screen scales them).

    Parameters
    ----------
    table : pd.DataFrame
        Screen table with US inputs, ``emde`` and ``rate_diff``.

    Returns
    -------
    pd.DataFrame
        The same table with ``<input>_x_emde``, ``<input>_x_rate`` and
        ``fed_taylor_gap_x_follow`` columns.
    """
    for feature in (*FED_STANCE, *PARTY_CONTROL, *UNCERTAINTY):
        table[f"{feature}_x_emde"] = table[feature] * table["emde"]
    for feature in (*FED_STANCE, *UNCERTAINTY):
        table[f"{feature}_x_rate"] = table[feature] * table["rate_diff"]
    table["fed_taylor_gap_x_follow"] = table["fed_taylor_gap"] * table["follow_beta"]
    return table


def interaction_blocks(base: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """
    Models with each block and its interactions added to ``base``.

    Parameters
    ----------
    base : tuple[str, ...]
        Baseline inputs.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Model name -> inputs.
    """
    return {
        "Fed stance + interactions": (*base, "fed_taylor_gap", "fed_taylor_gap_x_emde", "fed_taylor_gap_x_rate",
                                      "fed_taylor_gap_x_follow"),
        "Party control + interactions": (*base, *PARTY_CONTROL, *(f"{f}_x_emde" for f in PARTY_CONTROL)),
        "Uncertainty + interactions": (*base, *UNCERTAINTY, *(f"{f}_x_emde" for f in UNCERTAINTY),
                                       *(f"{f}_x_rate" for f in UNCERTAINTY)),
    }


# --------------------------------------------------------------------------- resampled inputs

def shuffle_years(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Placebo: reorder whole calendar years of a monthly table.

    Parameters
    ----------
    frame : pd.DataFrame
        Monthly inputs on a PeriodIndex.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Same index; the calendar is refilled month by month with the years
        in random order, all columns moving together. Keeps the persistence
        of each series but breaks its timing with exchange rates.
    """
    years = frame.index.year
    order = np.random.default_rng(seed).permutation(np.unique(years))
    values = np.concatenate([frame[years == year].to_numpy() for year in order])[:len(frame)]
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def permute_across_currencies(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Placebo: within each month, give each currency another currency's inputs.

    Parameters
    ----------
    frame : pd.DataFrame
        Per-currency inputs on a (period, currency) index.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Same index; keeps the timing but breaks the link to each country.
    """
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for _, rows in frame.groupby(level="period").indices.items():
        out.iloc[rows] = frame.iloc[rng.permutation(rows)].to_numpy()
    return out


def add_noise(frame: pd.DataFrame, seed: int, scale: float) -> pd.DataFrame:
    """
    Add Gaussian noise proportional to each column's standard deviation.

    Parameters
    ----------
    frame : pd.DataFrame
        Inputs.
    seed : int
        Random seed.
    scale : float
        Noise standard deviation in units of the column's standard deviation.

    Returns
    -------
    pd.DataFrame
        Noisy inputs.
    """
    rng = np.random.default_rng(seed)
    return frame + rng.normal(size=frame.shape) * frame.std().to_numpy() * scale


# --------------------------------------------------------------------------- parallel workers

_WORKER: dict[str, PoliticsStudy] = {}


def _init_worker(lagged: bool) -> None:
    _WORKER["study"] = PoliticsStudy(StudySettings.from_json(), lagged=lagged)


def _resampled_forecast(kind: str, block: str, horizon: int, seed: int) -> tuple:
    """Worker: forecasts of one block with placebo or noisy inputs (`run_robustness`, `run_fed_confirmation`)."""
    study = _WORKER["study"]
    s = study.settings
    confirmation = kind == "confirmation placebo"
    if kind == "follow placebo":
        table = study.table(horizon, follow=permute_across_currencies(study.follow, seed))
    elif kind == "noise":
        table = study.table(horizon, political=add_noise(study.political, seed, s.noise_scale_sd))
    else:
        table = study.table(horizon, political=shuffle_years(study.political, seed), credit_off=confirmation)
    base = BASE_FEATURES_NO_CREDIT if confirmation else BASE_FEATURES
    wide, _ = study.forecast(table, {block: (*base, *BLOCKS.get(block, ALL_POLITICAL))}, horizon,
                             confirmation=confirmation)
    return kind, block, horizon, seed, wide, SOLVER_FALLBACKS["count"]


def _positive_control_forecast(kind: str, rho: float, seed: int) -> tuple:
    """Worker: forecasts with a synthetic input of known correlation with the target."""
    study = _WORKER["study"]
    horizon = study.settings.main_horizon
    table = study.table(horizon)
    table["synthetic"] = synthetic_signal(table, kind, rho, seed)
    wide, _ = study.forecast(table, {"signal": (*BASE_FEATURES, "synthetic")}, horizon)
    return kind, rho, seed, wide


def parallel_map(function: Callable, jobs: list[tuple], *, lagged: bool = True, workers: int | None = None) -> list:
    """
    Run jobs in separate processes, each holding its own PoliticsStudy.

    Parameters
    ----------
    function : Callable
        Module-level worker taking the job's arguments.
    jobs : list[tuple]
        Arguments of each call.
    lagged : bool
        Inputs loaded by the workers.
    workers : int | None
        Number of processes; all cores but one when None, 1 runs in-process.

    Returns
    -------
    list
        Results in job order.
    """
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        _init_worker(lagged)
        return [function(*job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(lagged,),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, *zip(*jobs), chunksize=4))


def _merge_baseline(wide: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Attach the baseline column of `base` to forecasts of another run on the same rows."""
    return wide.merge(base[["origin", "currency", BASELINE]], on=["origin", "currency"])


def _save(tables: dict[str, pd.DataFrame | dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if isinstance(table, dict):
            (directory / f"{name}.json").write_text(json.dumps(table, indent=2) + "\n")
        else:
            table.to_csv(directory / f"{name}.csv", index=False)


# --------------------------------------------------------------------------- experiments

def run_frozen_screen(study: PoliticsStudy, out: Path, workers: int | None = None) -> dict:
    """
    First screen: one fit to December 2019, penalty chosen on 2020-2022, test 2023-2026.

    Uses `context_screen.run_context_screen` with the settings of
    config/clustering_exogenous.json, unchanged. Superseded by the yearly
    refits of `run_robustness`, kept because it produced the first numbers.

    Parameters
    ----------
    study : PoliticsStudy
        Loaded study.
    out : Path
        Output folder.
    workers : int | None
        Unused (single fit per horizon).

    Returns
    -------
    dict
        ``summary`` table.
    """
    frozen = json.loads(FROZEN_SCREEN_CONFIG.read_text())
    models = {BASELINE: BASE_FEATURES, **{f"A + {b}": (*BASE_FEATURES, *c) for b, c in POLITICAL_BLOCKS.items()},
              "A + all political": (*BASE_FEATURES, *ALL_POLITICAL)}
    rows = []
    for horizon in study.settings.horizons:
        result = run_context_screen(study.table(horizon), fit_end=frozen["fit_end"],
                                    validation_end=frozen["validation_end"], l2_grid=tuple(frozen["ridge_l2_grid"]),
                                    minimum_training_months=frozen["minimum_training_months"], models=models)
        test = result.predictions[result.predictions.split.eq("test")]
        wide = forecasts_to_wide(test)
        for sample, all_currencies in (("34 currencies", False), ("39 currencies", True)):
            for model in models:
                if model != BASELINE:
                    rows.append({"horizon": horizon, "sample": sample, "model": model,
                                 **study.compare(wide, model, horizon, all_currencies=all_currencies)})
    tables = {"summary": pd.DataFrame(rows)}
    _save(tables, out)
    return tables


def run_robustness(study: PoliticsStudy, out: Path, workers: int | None = None) -> dict:
    """
    Yearly refits 2010-2026 with placebo, noise, per-year and per-administration checks.

    Protocol (17 November 2026): primary test "all political" at 3 months, 34
    currencies; Holm correction over the block x horizon Clark-West tests.

    Parameters
    ----------
    study : PoliticsStudy
        Loaded study (lagged inputs).
    out : Path
        Output folder.
    workers : int | None
        Processes for the resampled backtests.

    Returns
    -------
    dict
        ``summary``, ``yearly``, ``by_administration``, ``resamples``,
        ``coefficients`` tables.
    """
    s = study.settings
    blocks = {**POLITICAL_BLOCKS, "all political": ALL_POLITICAL}
    real, coefs = {}, []
    for horizon in s.horizons:
        wide, co = study.forecast(study.table(horizon),
                                  {BASELINE: BASE_FEATURES, **{b: (*BASE_FEATURES, *c) for b, c in blocks.items()}},
                                  horizon)
        real[horizon] = wide
        coefs.append(co.assign(horizon=horizon))
    coefs = pd.concat(coefs, ignore_index=True)

    jobs = [("placebo", b, h, seed) for b in blocks for h in s.horizons for seed in range(s.placebo_draws)]
    jobs += [("noise", b, h, s.noise_seed_offset + seed) for b in blocks for h in s.horizons
             for seed in range(s.noise_draws)]
    draws = []
    for kind, block, horizon, seed, wide, _ in parallel_map(_resampled_forecast, jobs, workers=workers):
        merged = _merge_baseline(wide, real[horizon])
        draws.append({"kind": kind, "block": block, "horizon": horizon, "seed": seed,
                      "gain_without5": study.compare(merged, block, horizon)["gain_pp"],
                      "gain_all": study.compare(merged, block, horizon, all_currencies=True)["gain_pp"]})
    draws = pd.DataFrame(draws)

    rows, yearly, admin = [], [], []
    for block in blocks:
        for horizon in s.horizons:
            wide = real[horizon]
            main = study.compare(wide, block, horizon)
            sample = select_rows(wide, exclude=s.excluded_currencies)
            origins = pd.PeriodIndex(sample.origin, freq="M")
            resampled = draws[(draws.block == block) & (draws.horizon == horizon)]
            placebo = resampled[resampled.kind == "placebo"].gain_without5
            noise = resampled[resampled.kind == "noise"].gain_without5
            signs = coefs[(coefs.model == block) & (coefs.horizon == horizon) & coefs.feature.isin(blocks[block])]
            consistency = signs.groupby("feature").coef.apply(lambda c: max((c > 0).mean(), (c < 0).mean()))
            for year, gain in gain_by_group(sample, block, BASELINE, pd.Series(origins.year, index=sample.index)).items():
                yearly.append({"block": block, "horizon": horizon, "year": int(year), "gain_pp": gain})
            for name, (first, last) in s.administrations.items():
                inside = (origins >= pd.Period(first, "M")) & (origins <= pd.Period(last, "M"))
                kept = sample[~np.asarray(inside)]
                admin.append({"block": block, "horizon": horizon, "dropped": name,
                              "gain_pp": compare_models(kept, block, BASELINE, horizon)["gain_pp"]})
            rows.append({"block": block, "horizon": horizon, "baseline_r2_without5": main["baseline_r2"],
                         "gain_without5_pp": main["gain_pp"],
                         "gain_all_pp": study.compare(wide, block, horizon, all_currencies=True)["gain_pp"],
                         "cw_p": main["cw_p"], "currencies_improved": main["currencies_improved"],
                         "placebo_p": placebo_pvalue(main["gain_pp"], placebo),
                         "placebo_95pct_pp": placebo.quantile(.95), "noise_median_gain_pp": noise.median(),
                         "coef_sign_consistency": consistency.mean()})
    summary = pd.DataFrame(rows)
    summary["cw_p_holm"] = holm_adjust(summary.cw_p)
    yearly, admin = pd.DataFrame(yearly), pd.DataFrame(admin)
    summary = summary.merge(admin.groupby(["block", "horizon"]).gain_pp.min()
                            .rename("min_gain_dropping_one_admin_pp").reset_index())
    summary = summary.merge(yearly.assign(positive=yearly.gain_pp > 0).groupby(["block", "horizon"]).positive.mean()
                            .rename("share_years_positive").reset_index())
    tables = {"summary": summary, "yearly": yearly, "by_administration": admin, "resamples": draws,
              "coefficients": coefs}
    _save(tables, out)
    return tables


def run_fed_confirmation(study: PoliticsStudy, out: Path, workers: int | None = None) -> dict:
    """
    Fed stance on 2004-2009, a period never used for evaluation before.

    Protocol: docs/us_politics/fed_stance_confirmation_protocol.md. Credit-off
    baseline (dollar-credit data start too late), refits from January 2004,
    24-month validation, original penalty grid. Confirmed only if, at 3
    months on 34 currencies, the 2004-2009 gain is positive and Clark-West
    p < 0.05. The wide-grid rows of the summary are a secondary check added
    after the penalty-grid diagnostic; they do not enter the verdict.

    Parameters
    ----------
    study : PoliticsStudy
        Loaded study (lagged inputs).
    out : Path
        Output folder.
    workers : int | None
        Processes for the placebo backtests.

    Returns
    -------
    dict
        ``summary``, ``placebo`` and ``coefficients`` (Fed-stance coefficient
        per refit) tables, ``verdict`` dict.
    """
    s = study.settings
    windows = {"2004-2009 (confirmation)": (s.confirmation_start, s.confirmation_last),
               "2010-2026": (s.eval_start, None)}
    models = {BASELINE: BASE_FEATURES_NO_CREDIT, "Fed stance": (*BASE_FEATURES_NO_CREDIT, *FED_STANCE)}
    rows, coefficients = [], []
    for grid, wide_grid in (("original", False), ("wide", True)):  # the protocol's grid is "original"
        for horizon in s.horizons:
            wide, coefs = study.forecast(study.table(horizon, credit_off=True), models, horizon, confirmation=True,
                                         wide_grid=wide_grid)
            coefficients.append(coefs[coefs.feature.isin(FED_STANCE)].assign(grid=grid, horizon=horizon))
            for window, (first, last) in windows.items():
                for sample, all_currencies in (("34 currencies", False), ("39 currencies", True)):
                    rows.append({"grid": grid, "horizon": horizon, "window": window, "sample": sample,
                                 **study.compare(wide, "Fed stance", horizon, all_currencies=all_currencies,
                                                 first=first, last=last)})
    summary = pd.DataFrame(rows)
    primary = summary[(summary.grid == "original") & (summary.horizon == s.main_horizon)
                      & (summary.window == "2004-2009 (confirmation)") & (summary["sample"] == "34 currencies")].iloc[0]
    base, _ = study.forecast(study.table(s.main_horizon, credit_off=True), {BASELINE: BASE_FEATURES_NO_CREDIT},
                             s.main_horizon, confirmation=True)
    jobs = [("confirmation placebo", "Fed stance", s.main_horizon, seed) for seed in range(s.placebo_draws)]
    placebo = pd.Series([study.compare(_merge_baseline(wide, base), "Fed stance", s.main_horizon,
                                       first=s.confirmation_start, last=s.confirmation_last)["gain_pp"]
                         for *_, wide, _ in parallel_map(_resampled_forecast, jobs, workers=workers)], name="gain_pp")
    confirmed = primary.gain_pp > 0 and primary.cw_p < s.significance_level
    verdict = {"verdict": "CONFIRMED" if confirmed else "NOT CONFIRMED", "primary_gain_pp": float(primary.gain_pp),
               "primary_cw_p": float(primary.cw_p), "placebo_p": placebo_pvalue(primary.gain_pp, placebo)}
    tables = {"summary": summary, "placebo": placebo.to_frame(), "coefficients": pd.concat(coefficients),
              "verdict": verdict}
    _save(tables, out)
    return tables


def run_fed_following(study: PoliticsStudy, out: Path, workers: int | None = None) -> dict:
    """
    Does it matter whether a central bank follows the Fed or moves independently?

    Protocol: docs/us_politics/fed_following_protocol.md. Useful only if, at 3
    months on 34 currencies, the 2010-2026 gain is positive with Clark-West
    p < 0.05 and the 2004-2009 gain (credit-off baseline) is positive.

    Parameters
    ----------
    study : PoliticsStudy
        Loaded study (lagged inputs).
    out : Path
        Output folder.
    workers : int | None
        Processes for the placebo backtests.

    Returns
    -------
    dict
        ``summary`` and ``placebo`` tables, ``verdict`` dict.
    """
    s = study.settings
    block = "follow the Fed"
    rows, main_wide = [], None  # original penalty grid, as in the protocol
    for period in ("2010-2026", "2004-2009"):
        confirmation = period == "2004-2009"
        base = BASE_FEATURES_NO_CREDIT if confirmation else BASE_FEATURES
        for horizon in s.horizons:
            wide, _ = study.forecast(study.table(horizon, credit_off=confirmation),
                                     {BASELINE: base, block: (*base, *FOLLOW_THE_FED)}, horizon,
                                     confirmation=confirmation)
            if not confirmation and horizon == s.main_horizon:
                main_wide = wide
            last = s.confirmation_last if confirmation else None
            for sample, all_currencies in (("34 currencies", False), ("39 currencies", True)):
                rows.append({"period": period, "horizon": horizon, "sample": sample,
                             **study.compare(wide, block, horizon, all_currencies=all_currencies, last=last)})
    summary = pd.DataFrame(rows)
    pick = lambda period: summary[(summary.period == period) & (summary.horizon == s.main_horizon)
                                  & (summary["sample"] == "34 currencies")].iloc[0]
    main, confirm = pick("2010-2026"), pick("2004-2009")
    jobs = [("follow placebo", block, s.main_horizon, seed) for seed in range(s.placebo_draws)]
    placebo = pd.Series([study.compare(_merge_baseline(wide, main_wide), block, s.main_horizon)["gain_pp"]
                         for *_, wide, _ in parallel_map(_resampled_forecast, jobs, workers=workers)], name="gain_pp")
    useful = main.gain_pp > 0 and main.cw_p < s.significance_level and confirm.gain_pp > 0
    verdict = {"verdict": "USEFUL" if useful else "NOT USEFUL", "gain_2010_2026_pp": float(main.gain_pp),
               "cw_p_2010_2026": float(main.cw_p), "gain_2004_2009_pp": float(confirm.gain_pp),
               "placebo_p": placebo_pvalue(main.gain_pp, placebo)}
    tables = {"summary": summary, "placebo": placebo.to_frame(), "verdict": verdict}
    _save(tables, out)
    return tables


def synthetic_signal(table: pd.DataFrame, kind: str, rho: float, seed: int) -> np.ndarray:
    """
    Synthetic input with correlation ``rho`` with the realised target.

    Parameters
    ----------
    table : pd.DataFrame
        Screen table with a ``target`` column.
    kind : str
        "currency-specific" (standardised target plus noise) or "common to
        all currencies" (standardised cross-currency mean target plus one
        noise draw per month, shared by all currencies).
    rho : float
        Correlation with the signal; the true R2 is rho squared.
    seed : int
        Random seed of the noise.

    Returns
    -------
    np.ndarray
        One value per table row. Looks into the future by construction:
        a test of the method's power, never a forecast.
    """
    target = table["target"]
    if kind == "currency-specific":
        signal = (target - target.mean()) / target.std()
        noise = np.random.default_rng(seed).standard_normal(len(table))
    else:
        common = target.groupby(level="period").transform("mean")
        signal = (common - common.mean()) / common.std()
        months = table.index.get_level_values("period")
        draws = pd.Series(np.random.default_rng(seed).standard_normal(months.nunique()), index=months.unique())
        noise = draws.reindex(months).to_numpy()
    return rho * signal.to_numpy() + np.sqrt(1 - rho ** 2) * noise


def run_null_diagnostics(study: PoliticsStudy, out: Path, workers: int | None = None) -> dict:
    """
    Is "no effect" a property of the inputs or of the test?

    (a) Positive control: synthetic inputs with a known correlation with the
    3-month target, currency-specific or common to all currencies.
    (b) Penalty grid: each block with the original and a wider Ridge grid,
    and the share of refits choosing the largest penalty.

    Parameters
    ----------
    study : PoliticsStudy
        Loaded study (lagged inputs).
    out : Path
        Output folder.
    workers : int | None
        Processes for the positive-control backtests.

    Returns
    -------
    dict
        ``positive_control`` and ``penalty_grid`` tables.
    """
    s = study.settings
    horizon = s.main_horizon
    table = study.table(horizon)
    base, _ = study.forecast(table, {BASELINE: BASE_FEATURES}, horizon)
    jobs = [(kind, rho, seed) for kind in ("currency-specific", "common to all currencies")
            for rho in s.control_correlations for seed in range(s.control_seeds)]
    control = pd.DataFrame([{"kind": kind, "rho": rho, "true_r2_pct": 100 * rho ** 2, "seed": seed,
                             **study.compare(_merge_baseline(wide, base), "signal", horizon)}
                            for kind, rho, seed, wide in parallel_map(_positive_control_forecast, jobs,
                                                                      workers=workers)])
    grid_rows = []
    models = {BASELINE: BASE_FEATURES, **{b: (*BASE_FEATURES, *c) for b, c in BLOCKS.items()}}
    for grid_name, wide_grid in (("original", False), ("wide", True)):
        largest = max(s.wide_grid if wide_grid else s.original_grid)
        wide, coefs = study.forecast(table, models, horizon, wide_grid=wide_grid)
        picks = coefs.drop_duplicates(["model", "refit"])
        for model in models:
            chosen = picks[picks.model == model].l2
            row = {"grid": grid_name, "model": model, "median_l2": chosen.median(),
                   "share_at_largest": float((chosen == largest).mean())}
            if model != BASELINE:
                row.update(study.compare(wide, model, horizon))
            grid_rows.append(row)
    tables = {"positive_control": control, "penalty_grid": pd.DataFrame(grid_rows)}
    _save(tables, out)
    return tables


def run_interactions_timing(study: PoliticsStudy, out: Path, workers: int | None = None) -> dict:
    """
    (c) Interactions with EMDE status and rate differentials; (d) no-lag upper bound.

    Protocol: docs/us_politics/interactions_timing_protocol.md. Wide penalty
    grid. An interaction block is useful only if its 2010-2026 gain is
    positive with Holm-corrected Clark-West p < 0.05 and its 2004-2009 gain
    is positive.

    Parameters
    ----------
    study : PoliticsStudy
        Loaded study (lagged inputs); the no-lag inputs are loaded here.
    out : Path
        Output folder.
    workers : int | None
        Unused.

    Returns
    -------
    dict
        ``interactions`` and ``timing`` tables.
    """
    s = study.settings
    horizon = s.main_horizon
    wide, _ = study.forecast(study.table(horizon, interactions=True),
                             {BASELINE: BASE_FEATURES, **interaction_blocks(BASE_FEATURES)}, horizon, wide_grid=True)
    wide_off, _ = study.forecast(study.table(horizon, credit_off=True, interactions=True),
                                 {BASELINE: BASE_FEATURES_NO_CREDIT, **interaction_blocks(BASE_FEATURES_NO_CREDIT)},
                                 horizon, wide_grid=True, confirmation=True)
    rows = []
    for name in interaction_blocks(BASE_FEATURES):
        later = study.compare(wide, name, horizon)
        earlier = study.compare(wide_off, name, horizon, last=s.confirmation_last)
        rows.append({"block": name, "gain_2010_2026_pp": later["gain_pp"], "cw_p_2010_2026": later["cw_p"],
                     "currencies_improved_2010_2026": later["currencies_improved"],
                     "gain_2004_2009_pp": earlier["gain_pp"], "cw_p_2004_2009": earlier["cw_p"]})
    interactions = pd.DataFrame(rows)
    interactions["cw_p_holm"] = holm_adjust(interactions.cw_p_2010_2026)
    interactions["useful"] = ((interactions.gain_2010_2026_pp > 0) & (interactions.cw_p_holm < s.significance_level)
                              & (interactions.gain_2004_2009_pp > 0))

    timing = []
    blocks = {"Party control": PARTY_CONTROL, "Uncertainty": UNCERTAINTY, "Fed stance": FED_STANCE,
              "Follow the Fed": FOLLOW_THE_FED}
    for lagged in (True, False):
        timed = study if lagged else PoliticsStudy(s, lagged=False, panel=study.panel)
        for h in (1, 3):
            wide, _ = timed.forecast(timed.table(h), {BASELINE: BASE_FEATURES,
                                                      **{b: (*BASE_FEATURES, *c) for b, c in blocks.items()}},
                                     h, wide_grid=True)
            for block in blocks:
                timing.append({"timing": "with lags" if lagged else "no lag (upper bound)", "horizon": h,
                               "block": block, **timed.compare(wide, block, h)})
    tables = {"interactions": interactions, "timing": pd.DataFrame(timing)}
    _save(tables, out)
    return tables


EXPERIMENTS: dict[str, Callable[[PoliticsStudy, Path, int | None], dict]] = {
    "frozen_screen": run_frozen_screen,
    "robustness": run_robustness,
    "fed_confirmation": run_fed_confirmation,
    "fed_following": run_fed_following,
    "null_diagnostics": run_null_diagnostics,
    "interactions_timing": run_interactions_timing,
}


def run_experiments(names: Iterable[str], *, output_dir: Path = DEFAULT_OUTPUT_DIR, workers: int | None = None,
                    settings: StudySettings | None = None) -> dict[str, dict]:
    """
    Run several experiments on one loaded study.

    Parameters
    ----------
    names : Iterable[str]
        Keys of EXPERIMENTS.
    output_dir : Path
        Each experiment writes to ``output_dir/<name>/``.
    workers : int | None
        Processes for resampled backtests.
    settings : StudySettings | None
        Study constants; config/us_politics.json when None.

    Returns
    -------
    dict[str, dict]
        Experiment name -> its result tables.
    """
    study = PoliticsStudy(settings or StudySettings.from_json())
    return {name: EXPERIMENTS[name](study, Path(output_dir) / name, workers) for name in names}
