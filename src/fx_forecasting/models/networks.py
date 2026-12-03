"""Compact tanh networks for matched, standardized currency forecasts."""

from dataclasses import dataclass

import numpy as np


_ARCHITECTURES = ("shared", "embedding", "individual")


@dataclass
class CompactNetwork:
    """A fitted network that predicts standardized changes for trained currencies."""

    architecture: str
    n_features: int
    n_currencies: int
    hidden: int
    embedding_dim: int
    trained_currency_ids: tuple[int, ...]
    parameters: dict[str, np.ndarray]
    history: list[dict[str, int | float | None]]
    best_epoch: int

    @property
    def parameter_count(self) -> int:
        """Count all parameters, including rows or banks reserved for unseen IDs."""
        return sum(array.size for array in self.parameters.values())

    @property
    def active_parameter_count(self) -> int:
        """Count parameters belonging to the fitted shared layers and currency IDs."""
        active_currencies = len(self.trained_currency_ids)
        if self.architecture == "individual":
            return self.parameter_count // self.n_currencies * active_currencies
        return self.parameter_count - (self.n_currencies - active_currencies) * self.embedding_dim

    def predict(self, x, currency_ids) -> np.ndarray:
        """Predict one value per input row, preserving the supplied row order."""
        x, currency_ids = _validate_inputs(x, currency_ids, self.n_currencies)
        if x.shape[1] != self.n_features:
            raise ValueError(f"x must have {self.n_features} columns")
        _require_trained_ids(currency_ids, self.trained_currency_ids)
        return _predict(self.parameters, self.architecture, x, currency_ids)

    def metadata(self, *, include_parameters: bool = False) -> dict:
        """Return fit diagnostics and, optionally, parameters as JSON-ready lists."""
        result = {
            "architecture": self.architecture,
            "n_features": self.n_features,
            "n_currencies": self.n_currencies,
            "hidden": self.hidden,
            "embedding_dim": self.embedding_dim,
            "trained_currency_ids": list(self.trained_currency_ids),
            "parameter_count": self.parameter_count,
            "active_parameter_count": self.active_parameter_count,
            "best_epoch": self.best_epoch,
            "epochs_run": len(self.history),
            "history": [record.copy() for record in self.history],
        }
        if include_parameters:
            result["parameters"] = {name: array.tolist() for name, array in self.parameters.items()}
        return result


@dataclass(frozen=True)
class _PackedBatch:
    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    active: np.ndarray


def _validate_inputs(x, currency_ids, n_currencies):
    x = np.asarray(x, dtype=float)
    ids = np.asarray(currency_ids)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("x must be a finite two-dimensional array with at least one feature")
    if ids.shape != (len(x),) or (len(ids) and ids.dtype.kind not in "iu"):
        raise ValueError("currency_ids must be a vector of integer IDs matching x")
    if (ids < 0).any() or (ids >= n_currencies).any():
        raise ValueError(f"currency_ids must be in [0, {n_currencies})")
    return x, ids.astype(np.intp, copy=False)


def _validate_data(x, y, currency_ids, sample_weight, n_currencies):
    x, currency_ids = _validate_inputs(x, currency_ids, n_currencies)
    y = np.asarray(y, dtype=float)
    if not len(x) or y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("y must be a nonempty finite vector matching x")
    weights = np.ones(len(x)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if (weights.shape != y.shape or not np.isfinite(weights).all()
            or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("sample_weight must be a finite nonnegative vector with positive total weight")
    positive = weights > 0
    if not positive.all():
        return x[positive], y[positive], currency_ids[positive], weights[positive]
    return x, y, currency_ids, weights


def _require_trained_ids(currency_ids, trained_ids):
    unseen = np.unique(currency_ids[~np.isin(currency_ids, trained_ids)])
    if unseen.size:
        raise ValueError(f"currency_ids include untrained IDs: {unseen.tolist()}")


def _normalized_weights(weights):
    relative = weights / weights.max()
    return relative / relative.sum()


def _pack_individual_rows(x, y, ids, weights, n_currencies):
    """Group variable-length currency histories for batched matrix products."""
    counts = np.bincount(ids, minlength=n_currencies)
    rows = np.argsort(ids, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(counts)))
    shape = (n_currencies, counts.max())
    packed_x = np.zeros((*shape, x.shape[1]))
    packed_y = np.zeros(shape)
    packed_weights = np.zeros(shape)
    for currency in np.flatnonzero(counts):
        selected = rows[offsets[currency]:offsets[currency + 1]]
        size = len(selected)
        packed_x[currency, :size] = x[selected]
        packed_y[currency, :size] = y[selected]
        packed_weights[currency, :size] = _normalized_weights(weights[selected])
    return _PackedBatch(packed_x, packed_y, packed_weights, counts > 0)


def _initialize_parameters(architecture, n_features, n_currencies, hidden, embedding_dim, seed):
    rng = np.random.default_rng(seed)
    input_dim = n_features + embedding_dim
    bank_shape = (n_currencies,) if architecture == "individual" else ()
    input_bound = np.sqrt(6.0 / (input_dim + hidden))
    output_bound = np.sqrt(6.0 / (hidden + 1))
    parameters = {
        "w1": rng.uniform(-input_bound, input_bound, (*bank_shape, input_dim, hidden)),
        "b1": np.zeros((*bank_shape, hidden)),
        "w2": rng.uniform(-output_bound, output_bound, (*bank_shape, hidden, 1)),
        "b2": np.zeros((*bank_shape, 1)),
    }
    if architecture == "embedding":
        parameters["embedding"] = rng.normal(0.0, 0.1, (n_currencies, embedding_dim))
    return parameters


def _dense_forward(parameters, x, embeddings=None):
    width = x.shape[1]
    preactivation = x @ parameters["w1"][:width] + parameters["b1"]
    if embeddings is not None:
        preactivation += embeddings @ parameters["w1"][width:]
    hidden = np.tanh(preactivation)
    return hidden, (hidden @ parameters["w2"] + parameters["b2"]).ravel()


def _predict(parameters, architecture, x, ids):
    if architecture == "individual":
        prediction = np.empty(len(x))
        for currency in np.unique(ids):
            selected = ids == currency
            bank = {name: values[currency] for name, values in parameters.items()}
            _, prediction[selected] = _dense_forward(bank, x[selected])
    else:
        embeddings = parameters["embedding"][ids] if architecture == "embedding" else None
        _, prediction = _dense_forward(parameters, x, embeddings)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("nonfinite network prediction")
    return prediction


def _individual_loss_and_grad(parameters, packed, l2):
    w1, w2 = parameters["w1"], parameters["w2"]
    hidden = np.tanh(packed.x @ w1 + parameters["b1"][:, None, :])
    error = (hidden @ w2).squeeze(-1) + parameters["b2"] - packed.y
    output_delta = (2 * packed.weights * error)[..., None]
    hidden_delta = (output_delta @ w2.swapaxes(1, 2)) * (1 - hidden ** 2)
    gradients = {
        "w1": packed.x.swapaxes(1, 2) @ hidden_delta,
        "b1": hidden_delta.sum(axis=1),
        "w2": hidden.swapaxes(1, 2) @ output_delta,
        "b2": output_delta.sum(axis=1),
    }
    loss = (packed.weights * error ** 2).sum()
    for name in ("w1", "w2"):
        weights = parameters[name][packed.active]
        loss += l2 * (weights ** 2).sum()
        gradients[name][packed.active] += 2 * l2 * weights
    return loss, gradients


def _loss_and_grad(parameters, architecture, x, y, ids, weights, l2, *, packed=None):
    """Return the training objective and exact parameter derivatives.

    The independent objective sums the separate currency losses. The fit history
    records their mean so its scale stays comparable across folds.
    """
    if architecture == "individual":
        if packed is None:
            packed = _pack_individual_rows(x, y, ids, weights, len(parameters["w1"]))
        return _individual_loss_and_grad(parameters, packed, l2)

    embeddings = parameters["embedding"][ids] if architecture == "embedding" else None
    hidden, prediction = _dense_forward(parameters, x, embeddings)
    error = prediction - y
    normalized = _normalized_weights(weights)
    output_delta = (2 * normalized * error)[:, None]
    hidden_delta = (output_delta @ parameters["w2"].T) * (1 - hidden ** 2)
    gradients = {
        "w1": x.T @ hidden_delta,
        "b1": hidden_delta.sum(axis=0),
        "w2": hidden.T @ output_delta,
        "b2": output_delta.sum(axis=0),
    }
    loss = normalized @ (error ** 2)
    if embeddings is not None:
        gradients["w1"] = np.concatenate((gradients["w1"], embeddings.T @ hidden_delta))
        embedding_delta = hidden_delta @ parameters["w1"][x.shape[1]:].T
        n_currencies = len(parameters["embedding"])
        gradients["embedding"] = np.column_stack([
            np.bincount(ids, weights=column, minlength=n_currencies)
            for column in embedding_delta.T
        ])
        active = np.bincount(ids, minlength=n_currencies) > 0
        active_embeddings = parameters["embedding"][active]
        loss += l2 * (active_embeddings ** 2).sum()
        gradients["embedding"][active] += 2 * l2 * active_embeddings
    for name in ("w1", "w2"):
        loss += l2 * (parameters[name] ** 2).sum()
        gradients[name] += 2 * l2 * parameters[name]
    return loss, gradients


def _clip_gradients(gradients, gradient_clip, n_models):
    """Clip the global gradient norm of each independently optimized model."""
    vectors = [gradient.reshape(n_models, -1) for gradient in gradients.values()]
    maxima = np.maximum.reduce([np.abs(vector).max(axis=1) for vector in vectors])
    scale = np.maximum(1.0, maxima)
    scaled_norm = np.sqrt(sum(((vector / scale[:, None]) ** 2).sum(axis=1) for vector in vectors))
    limit = gradient_clip / scale
    factor = np.ones(n_models)
    np.divide(limit, scaled_norm, out=factor, where=scaled_norm > limit)
    for vector in vectors:
        vector *= factor[:, None]


def fit_network(
    x, y, currency_ids, architecture, *, n_currencies, hidden=8, embedding_dim=2, epochs=40,
    learning_rate=0.01, l2=0.001, seed=0, sample_weight=None, validation=None, patience=10,
    gradient_clip=5.0,
) -> CompactNetwork:
    """Fit a one-hidden-layer tanh network with deterministic full-batch Adam.

    Inputs and targets are preprocessed by the caller. Shared models minimize
    weighted mean squared error plus L2 on weights. The embedding model adds a
    learned currency vector to the input and regularizes its active rows. The
    individual architecture fits separate networks, normalizing weights within
    each currency. Zero-weight rows contribute to neither training nor evaluation.

    With ``validation=(x, y, currency_ids, weights)``, select the epoch by weighted
    validation MSE and restore its parameters. Otherwise run exactly ``epochs``.
    """
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"architecture must be one of {_ARCHITECTURES}")
    for name, value in (("n_currencies", n_currencies), ("hidden", hidden), ("epochs", epochs),
                        ("patience", patience), ("embedding_dim", embedding_dim)):
        if (name == "embedding_dim" and architecture != "embedding"):
            continue
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and nonnegative")
    if not np.isfinite(gradient_clip) or gradient_clip <= 0:
        raise ValueError("gradient_clip must be finite and positive")

    n_currencies, hidden = int(n_currencies), int(hidden)
    embedding_dim = int(embedding_dim) if architecture == "embedding" else 0
    x, y, ids, weights = _validate_data(x, y, currency_ids, sample_weight, n_currencies)
    trained_ids = tuple(map(int, np.unique(ids)))
    if validation is not None:
        xv, yv, idv, wv = validation
        xv, yv, idv, wv = _validate_data(xv, yv, idv, wv, n_currencies)
        if xv.shape[1] != x.shape[1]:
            raise ValueError("validation x must have the same columns as training x")
        _require_trained_ids(idv, trained_ids)
        wv = _normalized_weights(wv)

    parameters = _initialize_parameters(architecture, x.shape[1], n_currencies, hidden, embedding_dim, seed)
    first_moments = {name: np.zeros_like(values) for name, values in parameters.items()}
    second_moments = {name: np.zeros_like(values) for name, values in parameters.items()}
    individual = architecture == "individual"
    packed = _pack_individual_rows(x, y, ids, weights, n_currencies) if individual else None
    loss_divisor = len(trained_ids) if individual else 1
    history = []
    best_epoch = int(epochs)
    best_mse = np.inf
    best_parameters = parameters
    beta1, beta2 = 0.9, 0.999

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for epoch in range(1, epochs + 1):
            loss, gradients = _loss_and_grad(parameters, architecture, x, y, ids, weights, l2, packed=packed)
            if not np.isfinite(loss) or any(not np.isfinite(grad).all() for grad in gradients.values()):
                raise FloatingPointError(f"nonfinite network training objective or gradients at epoch {epoch}")
            _clip_gradients(gradients, gradient_clip, n_currencies if individual else 1)
            for name, gradient in gradients.items():
                first_moments[name] *= beta1
                first_moments[name] += (1 - beta1) * gradient
                second_moments[name] *= beta2
                second_moments[name] += (1 - beta2) * gradient ** 2
                first_corrected = first_moments[name] / (1 - beta1 ** epoch)
                second_corrected = second_moments[name] / (1 - beta2 ** epoch)
                parameters[name] -= learning_rate * first_corrected / (np.sqrt(second_corrected) + 1e-8)

            validation_mse = None
            if validation is not None:
                residual = _predict(parameters, architecture, xv, idv) - yv
                validation_mse = float(wv @ (residual ** 2))
                if not np.isfinite(validation_mse):
                    raise FloatingPointError(f"nonfinite network validation MSE at epoch {epoch}")
                if validation_mse < best_mse:
                    best_mse = validation_mse
                    best_epoch = epoch
                    best_parameters = {name: array.copy() for name, array in parameters.items()}

            history.append({"epoch": epoch, "train_loss": float(loss / loss_divisor),
                            "validation_mse": validation_mse})
            if validation is not None and epoch - best_epoch >= patience:
                break

    return CompactNetwork(architecture, x.shape[1], n_currencies, hidden, embedding_dim,
                          trained_ids, best_parameters, history, best_epoch)
