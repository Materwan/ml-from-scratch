"""Tests for Model construction, YAML loading and the forward pass shapes."""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch.model import Model

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)


def test_weight_and_bias_shapes_follow_layer_sizes():
    model = Model(2, [(16, "relu"), (1, "sigmoid")], "logloss", 0.1)
    assert [W.shape for W in model.weights] == [(16, 2), (1, 16)]
    assert [b.shape for b in model.bias] == [(16, 1), (1, 1)]
    assert model.activation_fn == ["relu", "sigmoid"]


def test_from_yaml_reads_example_config():
    model = Model.from_yaml(EXAMPLE_YAML)
    assert model.input_size == 2
    assert model.nb_layers == 2
    assert model.lr == 1
    assert model.activation_fn == ["relu", "sigmoid"]
    assert model.weights[0].shape == (16, 2)


def test_forward_output_shape_for_single_layer_model():
    # Regression: a one-layer model (logistic regression) used to crash in forward.
    model = Model(2, [(1, "sigmoid")], "logloss", 0.1)
    y = model._forward(X)
    assert y.shape == (1, X.shape[1])


def test_forward_output_is_in_unit_interval():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1)
    y = model._forward(X)
    assert np.all(y > 0) and np.all(y < 1)


def test_forward_raises_on_bad_input_size():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1)
    with pytest.raises(ValueError):
        model._forward(np.zeros((3, 4)))


def test_rejects_non_int_layer_size():
    with pytest.raises(ValueError, match="must be int"):
        Model(2, [(3.0, "relu"), (1, "sigmoid")], "logloss", 0.1)


def test_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        Model(2, [(3, "tanh"), (1, "sigmoid")], "logloss", 0.1)


def test_rejects_unknown_loss():
    with pytest.raises(ValueError, match="loss"):
        Model(2, [(1, "sigmoid")], "mse", 0.1)


def test_rejects_relu_as_output_activation():
    with pytest.raises(ValueError, match="relu"):
        Model(2, [(3, "sigmoid"), (1, "relu")], "logloss", 0.1)


def test_rejects_softmax_output_with_binary_loss():
    with pytest.raises(ValueError, match="softmax"):
        Model(2, [(3, "softmax")], "logloss", 0.1)


def test_rejects_sigmoid_output_with_categorical_loss():
    with pytest.raises(ValueError, match="sigmoid"):
        Model(2, [(1, "sigmoid")], "categorical_logloss", 0.1)


def test_softmax_forward_gives_one_column_per_example_summing_to_one():
    np.random.seed(0)
    model = Model(2, [(4, "relu"), (3, "softmax")], "categorical_logloss", 0.1)
    y = model._forward(X)
    assert y.shape == (3, X.shape[1])
    np.testing.assert_allclose(y.sum(axis=0), 1.0)


def test_from_yaml_reads_categorical_config(tmp_path):
    config = tmp_path / "multiclass.yaml"
    config.write_text(
        "model:\n"
        "  input_size: 2\n"
        "  loss: categorical_logloss\n"
        "  learning_rate: 0.5\n"
        "  layers:\n"
        "    - size: 4\n"
        "      activation: relu\n"
        "    - size: 3\n"
        "      activation: softmax\n"
    )
    model = Model.from_yaml(str(config))
    assert model.loss.__name__ == "categorical_logloss"
    assert model.activation_fn == ["relu", "softmax"]
    assert model.lr == 0.5
    assert model.weights[-1].shape == (3, 4)
