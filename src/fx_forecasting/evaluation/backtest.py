"""Core monthly expanding forecasts with dated preprocessing and pre-2010 calibration."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from fx_forecasting.data.panel import build_feature_panel, LOCAL_FEATURES, GLOBAL_FEATURES
from fx_forecasting.evaluation.grouping_screen import make_screen_panel
from fx_forecasting.models.benchmarks import fit_ols_by_currency
from fx_forecasting.models.networks import fit_network

OPTIONAL = ("rate_diff", "inflation_diff")
CARRIES = ("rate_diff_carried", "inflation_diff_carried")
ARCHITECTURES = ("shared", "embedding", "individual")


def core_table(*, observations_path=None, sample_path=None):
    kwargs = {}
    if observations_path is not None:
        kwargs["observations"] = pd.read_parquet(observations_path)
    if sample_path is not None:
        kwargs["sample_path"] = Path(sample_path)
    panel = build_feature_panel(**kwargs)
    table = panel.local.copy()
    periods = table.index.get_level_values("period")
    for feature in GLOBAL_FEATURES:
        table[feature] = panel.global_features[feature].reindex(periods).to_numpy()
    for feature, kind in (("rate_diff", "policy"), ("inflation_diff", "inflation")):
        table[feature + "_carried"] = panel.provenance[[kind + "_carried_domestic", kind + "_carried_us"]].any(axis=1).astype(float)
    targets = make_screen_panel(panel.fx, (1, 3, 12))
    for horizon in (1, 3, 12):
        table[f"target_{horizon}m"] = targets[f"target_{horizon}m"].reindex(table.index)
    mandatory = [f for f in (*LOCAL_FEATURES, *GLOBAL_FEATURES) if f not in OPTIONAL]
    table["eligible_input"] = np.isfinite(table[mandatory]).all(axis=1)
    return table, panel


def feature_names(credit):
    return tuple(f for f in (*LOCAL_FEATURES, *GLOBAL_FEATURES)
                 if credit or not f.startswith("usd_credit_"))


def balanced_weights(ids):
    ids = np.asarray(ids, dtype=int)
    counts = np.bincount(ids)
    return 1. / counts[ids]


def train_mask(table, horizon, cutoff, minimum=36):
    periods = table.index.get_level_values("period")
    ids = table.index.get_level_values("currency")
    target = table[f"target_{horizon}m"].to_numpy(float)
    mask = table.eligible_input.to_numpy(bool) & np.isfinite(target) & ((periods + horizon) <= pd.Period(cutoff, "M"))
    counts = pd.Series(mask, index=ids).groupby(level=0).sum()
    supported = ids.map(counts).to_numpy(dtype=int) >= minimum
    return np.asarray(mask & supported, dtype=bool)


def score_mask(table, horizon, origin, training):
    periods = table.index.get_level_values("period")
    currencies = table.index.get_level_values("currency")
    supported = set(currencies[training])
    return np.asarray(table.eligible_input & np.isfinite(table[f"target_{horizon}m"])
                      & (periods == pd.Period(origin, "M")) & currencies.isin(supported), dtype=bool)


@dataclass
class CoreDesign:
    features: tuple
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    target_mean: float
    target_scale: float

    @classmethod
    def fit(cls, table, mask, features, target, ids):
        raw = table.loc[mask, list(features)].to_numpy(float)
        observed = np.isfinite(raw)
        if not len(raw) or not observed.any(axis=0).all():
            raise ValueError("Core design needs observations of each feature in this training fit")
        median = np.array([np.median(raw[observed[:, j], j]) for j in range(raw.shape[1])])
        filled = np.where(observed, raw, median)
        scale = filled.std(axis=0)
        weights = balanced_weights(ids); weights /= weights.sum()
        target_mean = float(weights @ target)
        target_scale = float(np.sqrt(weights @ (target - target_mean) ** 2))
        return cls(tuple(features), median, filled.mean(axis=0), np.where(scale > 1e-12, scale, 1.),
                   target_mean, target_scale if target_scale > 1e-12 else 1.)

    def transform(self, table):
        raw = table[list(self.features)].to_numpy(float)
        numeric = (np.where(np.isfinite(raw), raw, self.median) - self.mean) / self.scale
        missing = (~np.isfinite(table[list(OPTIONAL)].to_numpy(float))).astype(float)
        result = np.column_stack([numeric, missing, table[list(CARRIES)].to_numpy(float)])
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite core design")
        return result

    def target(self, y):
        return (np.asarray(y) - self.target_mean) / self.target_scale

    def inverse(self, y):
        return np.asarray(y) * self.target_scale + self.target_mean

    def metadata(self):
        return {"features": self.features, "median": self.median.tolist(), "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "target_mean": self.target_mean, "target_scale": self.target_scale,
                "extra_channels": ["rate_diff_missing", "inflation_diff_missing", *CARRIES]}


def equal_currency_rmse(actual, prediction, ids):
    errors = pd.Series((np.asarray(actual) - np.asarray(prediction)) ** 2, index=np.asarray(ids))
    return float(np.sqrt(errors.groupby(level=0).mean()).mean())


def parameter_hash(parameters):
    digest = hashlib.sha256()
    for name, value in sorted(parameters.items()):
        a = np.ascontiguousarray(value)
        digest.update(name.encode()); digest.update(str(a.shape).encode()); digest.update(a.tobytes())
    return digest.hexdigest()


@threadpool_limits.wrap(limits=1)
def calibrate(table, horizon, credit, config, currencies):
    settings = config["calibration"]
    minimum = config["minimum_training_rows_per_currency"]
    training = train_mask(table, horizon, settings["initial_fit_end"], minimum)
    periods = table.index.get_level_values("period")
    names = table.index.get_level_values("currency")
    eligible_ids = set(names[training])
    validation = np.asarray(table.eligible_input & np.isfinite(table[f"target_{horizon}m"])
                            & (periods >= pd.Period(settings["validation_start"], "M"))
                            & ((periods + horizon) <= pd.Period(settings["validation_target_end"], "M"))
                            & names.isin(eligible_ids), dtype=bool)
    if not training.any() or not validation.any():
        raise ValueError("Pre-2010 calibration infeasible")
    ids = names.map({c: i for i, c in enumerate(currencies)}).to_numpy(int)
    y = table[f"target_{horizon}m"].to_numpy(float)
    design = CoreDesign.fit(table, training, feature_names(credit), y[training], ids[training])
    x_train, x_val = design.transform(table.loc[training]), design.transform(table.loc[validation])
    y_train, y_val = design.target(y[training]), design.target(y[validation])
    w_train, w_val = balanced_weights(ids[training]), balanced_weights(ids[validation])
    records = []
    elastic = config["elastic_net"]
    for alpha in elastic["alpha_grid"]:
        for ratio in elastic["l1_ratio_grid"]:
            model = ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=elastic["max_iter"], tol=elastic["tol"], selection="cyclic")
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x_train, y_train, sample_weight=w_train)
            score = equal_currency_rmse(y[validation], design.inverse(model.predict(x_val)), ids[validation])
            records.append({"model": "elastic_net", "alpha": alpha, "l1_ratio": ratio, "validation_rmse": score})
    chosen = min(records, key=lambda r: (r["validation_rmse"], -r["alpha"], -r["l1_ratio"]))
    neural = config["neural"]
    epochs = {}
    for architecture in ARCHITECTURES:
        best = []
        for seed in neural["seeds"]:
            model = fit_network(x_train, y_train, ids[training], architecture, n_currencies=len(currencies),
                                hidden=neural["hidden"], embedding_dim=neural["embedding_dim"],
                                epochs=neural["calibration_max_epochs"], learning_rate=neural["learning_rate"],
                                l2=neural["l2"], seed=seed, sample_weight=w_train,
                                validation=(x_val, y_val, ids[validation], w_val), patience=neural["patience"],
                                gradient_clip=neural["gradient_clip"])
            best.append(model.best_epoch)
            records.append({"model": "nn_" + architecture, "seed": seed, "best_epoch": model.best_epoch,
                            "validation_rmse": equal_currency_rmse(y[validation], design.inverse(model.predict(x_val, ids[validation])), ids[validation]),
                            "history": model.history, "parameter_count": model.parameter_count})
        epochs[architecture] = int(np.median(best))
    return {"horizon": horizon, "credit": credit, "elastic_net": chosen,
            "epochs": epochs, "calibration": settings, "records": records,
            "training_rows": int(training.sum()), "validation_rows": int(validation.sum()),
            "training_currencies": int(len(eligible_ids)), "design": design.metadata(),
            "latest_training_endpoint": str((periods[training] + horizon).max()),
            "latest_validation_endpoint": str((periods[validation] + horizon).max())}


@threadpool_limits.wrap(limits=1)
def fit_origin(table, horizon, credit, origin, config, calibration, currencies, *, save_parameters=False):
    minimum = config["minimum_training_rows_per_currency"]
    training = train_mask(table, horizon, origin, minimum)
    evaluation = score_mask(table, horizon, origin, training)
    if not evaluation.any():
        return pd.DataFrame(), {}, {}
    names = table.index.get_level_values("currency")
    ids = names.map({c: i for i, c in enumerate(currencies)}).to_numpy(int)
    y = table[f"target_{horizon}m"].to_numpy(float)
    design = CoreDesign.fit(table, training, feature_names(credit), y[training], ids[training])
    x_train, x_test = design.transform(table.loc[training]), design.transform(table.loc[evaluation])
    y_train = design.target(y[training])
    weights = balanced_weights(ids[training])
    results = [("random_walk", -1, np.zeros(evaluation.sum()))]
    mean = pd.Series(y[training], index=ids[training]).groupby(level=0).mean()
    results.append(("currency_mean", -1, mean.reindex(ids[evaluation]).to_numpy()))
    benchmark_records = {}
    ar_column = design.features.index(f"fx_change_{horizon}m")
    taylor_columns = [design.features.index(f) for f in ("rate_diff", "inflation_diff", "reer_gap")]
    for model_name, columns in [("ar1", [ar_column]), ("taylor", taylor_columns)]:
        model = fit_ols_by_currency(x_train[:, columns], y[training], ids[training], len(currencies))
        results.append((model_name, -1, model.predict(x_test[:, columns], ids[evaluation])))
        benchmark_records[model_name] = {"coefficients": model.coefficients.tolist(), "row_counts": model.row_counts.tolist(),
                                          "coefficient_scale": "standardized predictors; raw target units; training-median fills for optional macro gaps"}
    elastic = config["elastic_net"]; chosen = calibration["elastic_net"]
    model = ElasticNet(alpha=chosen["alpha"], l1_ratio=chosen["l1_ratio"], max_iter=elastic["max_iter"], tol=elastic["tol"], selection="cyclic")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x_train, y_train, sample_weight=weights)
    results.append(("elastic_net", -1, design.inverse(model.predict(x_test))))
    benchmark_records["elastic_net"] = {"coef": model.coef_.tolist(), "intercept": float(model.intercept_), "n_iter": int(model.n_iter_)}
    neural = config["neural"]
    fits, saved = [], {}
    for architecture in ARCHITECTURES:
        predictions = []
        for seed in neural["seeds"]:
            model = fit_network(x_train, y_train, ids[training], architecture, n_currencies=len(currencies),
                                hidden=neural["hidden"], embedding_dim=neural["embedding_dim"],
                                epochs=calibration["epochs"][architecture], learning_rate=neural["learning_rate"],
                                l2=neural["l2"], seed=seed, sample_weight=weights, gradient_clip=neural["gradient_clip"])
            prediction = design.inverse(model.predict(x_test, ids[evaluation]))
            predictions.append(prediction); results.append(("nn_" + architecture, seed, prediction))
            fits.append({"model": "nn_" + architecture, "seed": seed, "epochs": model.best_epoch,
                         "parameter_count": model.parameter_count, "active_parameter_count": model.active_parameter_count,
                         "final_training_loss": model.history[-1]["train_loss"], "parameter_sha256": parameter_hash(model.parameters)})
            if save_parameters:
                for name, values in model.parameters.items():
                    saved[f"{architecture}_seed{seed}_{name}"] = values
        results.append(("nn_" + architecture, -1, np.mean(predictions, axis=0)))
    frames = []
    for model_name, seed, prediction in results:
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite forecast; no silent fallback")
        frames.append(pd.DataFrame({"origin": str(origin), "currency": names[evaluation],
                                    "horizon": horizon, "credit": credit, "model": model_name, "seed": seed,
                                    "actual": y[evaluation], "prediction": prediction}))
    periods = table.index.get_level_values("period")
    metadata = {"origin": str(origin), "horizon": horizon, "credit": credit,
                "training_rows": int(training.sum()), "scored_rows": int(evaluation.sum()),
                "latest_training_endpoint": str((periods[training] + horizon).max()),
                "training_counts": pd.Series(names[training]).value_counts().to_dict(),
                "design": design.metadata(), "benchmarks": benchmark_records, "neural_fits": fits}
    assert pd.Period(metadata["latest_training_endpoint"], "M") <= pd.Period(origin, "M")
    return pd.concat(frames, ignore_index=True), metadata, saved
