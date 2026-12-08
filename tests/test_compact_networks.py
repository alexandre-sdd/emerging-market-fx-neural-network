"""Gradient, reproducibility, and checkpoint tests for compact currency networks."""

import json

import numpy as np
import pytest

from fx_forecasting.models.networks import _initialize_parameters, _loss_and_grad, fit_network


@pytest.mark.parametrize("architecture", ("shared", "embedding", "individual"))
def test_gradients_match_finite_differences(architecture):
    x = np.array([[0.5, -0.3], [0.2, 0.8], [-0.4, 0.0], [0.4, 0.6]])
    y = np.array([0.3, -0.1, 0.1, -0.5])
    ids = np.array([2, 0, 2, 2])
    weights = np.array([1.0, 3.0, 2.0, 0.5])
    parameters = _initialize_parameters(architecture, 2, 3, 2, 2 if architecture == "embedding" else 0, 42)
    _, derivatives = _loss_and_grad(parameters, architecture, x, y, ids, weights, 0.05)

    for name, array in parameters.items():
        for index in np.ndindex(array.shape):
            original = array[index]
            epsilon = 1e-6
            array[index] = original + epsilon
            upper, _ = _loss_and_grad(parameters, architecture, x, y, ids, weights, 0.05)
            array[index] = original - epsilon
            lower, _ = _loss_and_grad(parameters, architecture, x, y, ids, weights, 0.05)
            array[index] = original
            assert derivatives[name][index] == pytest.approx((upper - lower) / (2 * epsilon), abs=1e-8)


@pytest.mark.parametrize("architecture", ("shared", "embedding", "individual"))
def test_networks_train_and_repeat_with_same_seed(architecture):
    rng = np.random.default_rng(12)
    x = rng.uniform(-1, 1, (36, 2))
    ids = np.tile([1, 3], 18)
    y = np.tanh(0.9 * x[:, 0] - 0.5 * x[:, 1])
    settings = {"n_currencies": 4, "epochs": 80, "learning_rate": 0.035, "seed": 7}
    model = fit_network(x, y, ids, architecture, **settings)
    repeated = fit_network(x, y, ids, architecture, **settings)

    assert model.best_epoch == len(model.history) == 80
    assert all(record["validation_mse"] is None for record in model.history)
    assert model.history[-1]["train_loss"] < 0.15 * model.history[0]["train_loss"]
    forecast = model.predict(x, ids)
    assert np.mean((forecast - y) ** 2) < 0.01
    np.testing.assert_array_equal(forecast, repeated.predict(x, ids))
    assert model.history == repeated.history
    assert model.trained_currency_ids == (1, 3)

    bank_parameters = (x.shape[1] + 2) * model.hidden + 1
    if architecture == "individual":
        assert model.parameter_count == 4 * bank_parameters
        assert model.active_parameter_count == 2 * bank_parameters
    elif architecture == "embedding":
        assert model.parameter_count == bank_parameters + (model.hidden + 4) * model.embedding_dim
        assert model.active_parameter_count == bank_parameters + (model.hidden + 2) * model.embedding_dim
    else:
        assert model.parameter_count == model.active_parameter_count == bank_parameters
    metadata = json.loads(json.dumps(model.metadata(include_parameters=True), allow_nan=False))
    assert metadata["trained_currency_ids"] == [1, 3]
    for name, array in model.parameters.items():
        np.testing.assert_array_equal(metadata["parameters"][name], array)


def test_individual_networks_are_independent_even_with_clipping():
    x = np.array([[-1.0], [0.0], [1.0], [-1.0], [1.0]])
    ids = np.array([0, 0, 0, 2, 2])
    y = np.array([0.25, 1.0, -2.0, 0.8, -0.4])
    settings = {"n_currencies": 3, "hidden": 4, "epochs": 8, "gradient_clip": 0.03, "seed": 3}
    original = fit_network(x, y, ids, "individual", **settings)
    changed = fit_network(x, np.where(ids == 2, y * 300, y), ids, "individual", **settings)
    initialized = _initialize_parameters("individual", 1, 3, 4, 0, 3)

    for name in original.parameters:
        np.testing.assert_array_equal(original.parameters[name][0], changed.parameters[name][0])
        np.testing.assert_array_equal(original.parameters[name][1], initialized[name][1])
    assert not np.array_equal(original.predict(x[ids == 2], ids[ids == 2]),
                              changed.predict(x[ids == 2], ids[ids == 2]))


def test_embeddings_learn_currency_offsets_for_identical_economic_rows():
    x = np.zeros((8, 2))
    ids = np.repeat([0, 2], 4)
    y = np.repeat([-1.0, 1.0], 4)
    settings = {"n_currencies": 3, "epochs": 80, "learning_rate": 0.035, "seed": 9}
    embedding = fit_network(x, y, ids, "embedding", **settings)
    shared = fit_network(x, y, ids, "shared", **settings)
    initialized = _initialize_parameters("embedding", 2, 3, 8, 2, 9)["embedding"]

    np.testing.assert_allclose(embedding.predict(x, ids), y, atol=0.05)
    shared_forecast = shared.predict(x, ids)
    np.testing.assert_array_equal(shared_forecast, np.full(len(x), shared_forecast[0]))
    np.testing.assert_allclose(shared_forecast, 0, atol=0.01)
    np.testing.assert_array_equal(embedding.parameters["embedding"][1], initialized[1])


@pytest.mark.parametrize("architecture", ("shared", "embedding", "individual"))
def test_validation_selects_checkpoint_without_changing_training_updates(architecture):
    x = np.zeros((6, 1))
    ids = np.zeros(len(x), dtype=int)
    y = np.full(len(x), 1.0)
    weights = np.arange(1.0, len(x) + 1)
    opposite = np.linspace(-1, -2, len(x))
    settings = {"n_currencies": 1, "learning_rate": 0.04, "seed": 8}
    early = fit_network(x, y, ids, architecture, validation=(x, opposite, ids, weights),
                        epochs=10, patience=2, **settings)
    fixed = fit_network(x, y, ids, architecture, epochs=1, **settings)
    favorable = fit_network(x, y, ids, architecture, validation=(x, y, ids, weights),
                            epochs=10, patience=2, **settings)

    assert early.best_epoch == 1 and len(early.history) == 3
    assert favorable.best_epoch > early.best_epoch
    for name in fixed.parameters:
        np.testing.assert_array_equal(early.parameters[name], fixed.parameters[name])
    assert early.history[0]["validation_mse"] == pytest.approx(
        np.average((early.predict(x, ids) - opposite) ** 2, weights=weights))
    assert [epoch["train_loss"] for epoch in early.history] == [
        epoch["train_loss"] for epoch in favorable.history[:len(early.history)]
    ]


def test_network_rejects_invalid_rows_and_untrained_currency_ids():
    x = np.ones((4, 2))
    ids = np.array([0, 0, 1, 1])
    y = np.arange(4)
    settings = {"n_currencies": 3, "epochs": 1}
    with pytest.raises(ValueError, match="vector of integer IDs"):
        fit_network(x, y, ids.astype(float), "shared", **settings)
    with pytest.raises(ValueError, match="nonempty finite vector"):
        fit_network(x, y[:, None], ids, "shared", **settings)
    with pytest.raises(ValueError, match="positive total weight"):
        fit_network(x, y, ids, "shared", sample_weight=np.zeros(4), **settings)
    with pytest.raises(ValueError, match="untrained IDs"):
        fit_network(x, y, ids, "shared", validation=(x, y, ids + 1, None), **settings)
    model = fit_network(x, y, ids, "shared", sample_weight=[1, 1, 0, 0], **settings)
    assert model.trained_currency_ids == (0,)
    with pytest.raises(ValueError, match="untrained IDs"):
        model.predict(x, ids)
    with pytest.raises(ValueError, match="must have 2 columns"):
        model.predict(x[:, :1], np.zeros(len(x), dtype=int))
