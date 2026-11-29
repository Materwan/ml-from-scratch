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
    y = model.forward(X)
    assert y.shape == (1, X.shape[1])


def test_forward_output_is_in_unit_interval():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1)
    y = model.forward(X)
    assert np.all(y > 0) and np.all(y < 1)


def test_forward_raises_on_bad_input_size():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "logloss", 0.1)
    with pytest.raises(ValueError):
        model.forward(np.zeros((3, 4)))


def test_rejects_non_int_layer_size():
    with pytest.raises(ValueError, match="must be int"):
        Model(2, [(3.0, "relu"), (1, "sigmoid")], "logloss", 0.1)


def test_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        Model(2, [(3, "tanh"), (1, "sigmoid")], "logloss", 0.1)


def test_rejects_unknown_loss():
    with pytest.raises(ValueError, match="loss"):
        Model(2, [(1, "sigmoid")], "mse", 0.1)
