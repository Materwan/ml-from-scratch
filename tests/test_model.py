"""Tests for Model construction, config loading and the forward pass shapes."""

from pathlib import Path

import numpy as np
import pytest

import os

from ml_from_scratch.config import load_config
from ml_from_scratch.model import Model, _replace_with_retry

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
CATEGORICAL_MODEL = {
    "input_size": 2,
    "loss": "sparse_categorical_crossentropy",
    "learning_rate": 0.5,
    "layers": [{"size": 4, "activation": "relu"}, {"size": 3, "activation": "softmax"}],
}


def example_model() -> Model:
    data, *_ = load_config(EXAMPLE_YAML)
    return Model.from_conf(data["model"])


def test_weight_and_bias_shapes_follow_layer_sizes():
    model = Model(2, [(16, "relu"), (1, "sigmoid")], "binary_crossentropy", 0.1)
    assert [W.shape for W in model.weights] == [(16, 2), (1, 16)]
    assert [b.shape for b in model.bias] == [(16, 1), (1, 1)]
    assert model.activation_fn == ["relu", "sigmoid"]


def test_load_config_builds_model_from_example():
    model = example_model()
    assert model.input_size == 2
    assert model.nb_layers == 2
    assert model.lr == 1
    assert model.activation_fn == ["relu", "sigmoid"]
    assert model.weights[0].shape == (16, 2)


def test_biases_are_initialised_to_zero():
    model = Model(2, [(16, "relu"), (1, "sigmoid")], "binary_crossentropy", 0.1)
    assert all(np.all(b == 0) for b in model.bias)


def test_forward_output_shape_for_single_layer_model():
    # Regression: a one-layer model (logistic regression) used to crash in forward.
    model = Model(2, [(1, "sigmoid")], "binary_crossentropy", 0.1)
    y = model._forward(X)
    assert y.shape == (1, X.shape[1])


def test_forward_output_is_in_unit_interval():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "binary_crossentropy", 0.1)
    y = model._forward(X)
    assert np.all(y > 0) and np.all(y < 1)


def test_forward_raises_on_bad_input_size():
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "binary_crossentropy", 0.1)
    with pytest.raises(ValueError):
        model._forward(np.zeros((3, 4)))


def test_old_loss_names_are_rejected():
    # Renamed to binary_crossentropy / sparse_categorical_crossentropy.
    with pytest.raises(ValueError, match="binary_crossentropy"):
        Model(2, [(1, "sigmoid")], "logloss", 0.1)
    with pytest.raises(ValueError, match="sparse_categorical_crossentropy"):
        Model(2, [(3, "softmax")], "categorical_logloss", 0.1)


def test_replace_with_retry_retries_on_permission_error(tmp_path, monkeypatch):
    src, dst = tmp_path / "tmp.npz", tmp_path / "last.npz"
    src.write_text("weights")
    real_replace, calls = os.replace, []

    def flaky_replace(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError("file is locked")
        return real_replace(a, b)

    monkeypatch.setattr(os, "replace", flaky_replace)
    monkeypatch.setattr("ml_from_scratch.model.time.sleep", lambda s: None)

    _replace_with_retry(src, dst)

    assert len(calls) == 3
    assert dst.read_text() == "weights"


def test_replace_with_retry_gives_up_after_the_last_try(tmp_path, monkeypatch):
    src, dst = tmp_path / "tmp.npz", tmp_path / "last.npz"
    src.write_text("weights")
    calls = []

    def always_locked(a, b):
        calls.append(a)
        raise PermissionError("file is locked")

    monkeypatch.setattr(os, "replace", always_locked)
    monkeypatch.setattr("ml_from_scratch.model.time.sleep", lambda s: None)

    with pytest.raises(PermissionError):
        _replace_with_retry(src, dst, tries=3)
    assert len(calls) == 3


def test_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        Model(2, [(3, "tanh"), (1, "sigmoid")], "binary_crossentropy", 0.1)


def test_rejects_unknown_loss():
    with pytest.raises(ValueError, match="loss"):
        Model(2, [(1, "sigmoid")], "mse", 0.1)


def test_rejects_relu_as_output_activation():
    with pytest.raises(ValueError, match="relu"):
        Model(2, [(3, "sigmoid"), (1, "relu")], "binary_crossentropy", 0.1)


def test_rejects_softmax_output_with_binary_loss():
    with pytest.raises(ValueError, match="softmax"):
        Model(2, [(3, "softmax")], "binary_crossentropy", 0.1)


def test_rejects_sigmoid_output_with_categorical_loss():
    with pytest.raises(ValueError, match="sigmoid"):
        Model(2, [(1, "sigmoid")], "sparse_categorical_crossentropy", 0.1)


def test_softmax_forward_gives_one_column_per_example_summing_to_one():
    model = Model(2, [(4, "relu"), (3, "softmax")], "sparse_categorical_crossentropy", 0.1)
    y = model._forward(X)
    assert y.shape == (3, X.shape[1])
    np.testing.assert_allclose(y.sum(axis=0), 1.0)


def test_from_conf_reads_categorical_config():
    model = Model.from_conf(CATEGORICAL_MODEL)
    assert model.loss.__name__ == "sparse_categorical_crossentropy"
    assert model.activation_fn == ["relu", "softmax"]
    assert model.lr == 0.5
    assert model.weights[-1].shape == (3, 4)


def test_evaluate_does_not_change_weights_or_biases():
    from ml_from_scratch.dataset import split_batch

    Y = np.array([[0, 1, 1, 0]], dtype=float)
    model = Model(2, [(3, "relu"), (1, "sigmoid")], "binary_crossentropy", 0.1)
    W_before = [W.copy() for W in model.weights]
    b_before = [b.copy() for b in model.bias]

    loss = model._evaluate(split_batch(X, Y, 2))

    assert np.isfinite(loss)
    for before, after in zip(W_before, model.weights):
        np.testing.assert_array_equal(after, before)
    for before, after in zip(b_before, model.bias):
        np.testing.assert_array_equal(after, before)
