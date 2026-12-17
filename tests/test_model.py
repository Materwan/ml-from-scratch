"""Tests for Model construction, config loading and the forward pass shapes."""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch.config import check_config, load_config
from ml_from_scratch.model import Model

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
CATEGORICAL_MODEL = {
    "input_size": 2,
    "loss": "categorical_logloss",
    "learning_rate": 0.5,
    "seed": 1,
    "layers": [{"size": 4, "activation": "relu"}, {"size": 3, "activation": "softmax"}],
}


def test_weight_and_bias_shapes_follow_layer_sizes():
    model = Model(2, [(16, "relu"), (1, "sigmoid")], "logloss", 0.1, 42)
    assert [W.shape for W in model.weights] == [(16, 2), (1, 16)]
    assert [b.shape for b in model.bias] == [(16, 1), (1, 1)]
    assert model.activation_fn == ["relu", "sigmoid"]


def test_load_config_builds_model_from_example():
    model, _, _, _ = load_config(EXAMPLE_YAML)
    assert model.input_size == 2
    assert model.nb_layers == 2
    assert model.lr == 1
    assert model.activation_fn == ["relu", "sigmoid"]
    assert model.weights[0].shape == (16, 2)


def test_from_conf_uses_the_seed_it_is_given():
    model = Model.from_conf(CATEGORICAL_MODEL)
    assert model.seed == 1


def test_biases_are_initialised_to_zero():
    model = Model(2, [(16, "relu"), (1, "sigmoid")], "logloss", 0.1, 42)
    assert all(np.all(b == 0) for b in model.bias)


def test_forward_output_shape_for_single_layer_model():
    # Regression: a one-layer model (logistic regression) used to crash in forward.
    model = Model(2, [(1, "sigmoid")], "logloss", 0.1, 42)
    y = model._forward(X)
    assert y.shape == (1, X.shape[1])


def test_forward_output_is_in_unit_interval():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1, 42)
    y = model._forward(X)
    assert np.all(y > 0) and np.all(y < 1)


def test_forward_raises_on_bad_input_size():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1, 42)
    with pytest.raises(ValueError):
        model._forward(np.zeros((3, 4)))


def test_rejects_non_int_layer_size():
    with pytest.raises(ValueError, match="must be int"):
        Model(2, [(3.0, "relu"), (1, "sigmoid")], "logloss", 0.1, 42)


def test_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        Model(2, [(3, "tanh"), (1, "sigmoid")], "logloss", 0.1, 42)


def test_rejects_unknown_loss():
    with pytest.raises(ValueError, match="loss"):
        Model(2, [(1, "sigmoid")], "mse", 0.1, 42)


def test_rejects_relu_as_output_activation():
    with pytest.raises(ValueError, match="relu"):
        Model(2, [(3, "sigmoid"), (1, "relu")], "logloss", 0.1, 42)


def test_rejects_softmax_output_with_binary_loss():
    with pytest.raises(ValueError, match="softmax"):
        Model(2, [(3, "softmax")], "logloss", 0.1, 42)


def test_rejects_sigmoid_output_with_categorical_loss():
    with pytest.raises(ValueError, match="sigmoid"):
        Model(2, [(1, "sigmoid")], "categorical_logloss", 0.1, 42)


def test_softmax_forward_gives_one_column_per_example_summing_to_one():
    np.random.seed(0)
    model = Model(2, [(4, "relu"), (3, "softmax")], "categorical_logloss", 0.1, 42)
    y = model._forward(X)
    assert y.shape == (3, X.shape[1])
    np.testing.assert_allclose(y.sum(axis=0), 1.0)


def test_from_conf_reads_categorical_config():
    model = Model.from_conf(CATEGORICAL_MODEL)
    assert model.loss.__name__ == "categorical_logloss"
    assert model.activation_fn == ["relu", "softmax"]
    assert model.lr == 0.5
    assert model.weights[-1].shape == (3, 4)


def test_evaluate_does_not_change_weights_or_biases():
    from ml_from_scratch.dataset import split_batch

    Y = np.array([[0, 1, 1, 0]], dtype=float)
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1, 42)
    W_before = [W.copy() for W in model.weights]
    b_before = [b.copy() for b in model.bias]

    loss = model._evaluate(split_batch(X, Y, 2))

    assert np.isfinite(loss)
    for before, after in zip(W_before, model.weights):
        np.testing.assert_array_equal(after, before)
    for before, after in zip(b_before, model.bias):
        np.testing.assert_array_equal(after, before)
