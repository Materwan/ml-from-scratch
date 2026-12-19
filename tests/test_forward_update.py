"""Tests for Model.forward (reference values) and Model.update."""

import numpy as np
import pytest

from ml_from_scratch.model import Model

X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)


def make_model(arch, lr=0.1):
    """Hidden layers use ReLU, the output layer sigmoid."""
    layers = [(s, "relu") for s in arch[:-1]] + [(arch[-1], "sigmoid")]
    return Model(2, layers, "binary_crossentropy", lr)


def reference_forward(weights, biases, X):
    """Forward pass written directly in NumPy, used as the reference."""
    a = X
    for W, b in zip(weights[:-1], biases[:-1]):
        a = np.maximum(W @ a + b, 0.0)
    W, b = weights[-1], biases[-1]
    return 1 / (1 + np.exp(-(W @ a + b)))


@pytest.mark.parametrize("arch", [[1], [3, 1], [4, 3, 1], [5, 4, 3, 1]])
def test_forward_matches_reference(arch):
    np.random.seed(1)
    model = make_model(arch)
    expected = reference_forward(model.weights, model.bias, X)
    np.testing.assert_allclose(model._forward(X), expected, rtol=1e-10)


def test_update_applies_gradient_descent_step():
    np.random.seed(3)
    model = make_model([3, 1], lr=0.5)
    W_before = [W.copy() for W in model.weights]
    b_before = [b.copy() for b in model.bias]
    dW = [np.full_like(W, 2.0) for W in model.weights]
    db = [np.full_like(b, 4.0) for b in model.bias]

    model._update(dW, db)

    for i in range(model.nb_layers):
        np.testing.assert_allclose(model.weights[i], W_before[i] - 0.5 * 2.0)
        np.testing.assert_allclose(model.bias[i], b_before[i] - 0.5 * 4.0)


def test_update_with_zero_gradient_changes_nothing():
    np.random.seed(4)
    model = make_model([4, 3, 1])
    W_before = [W.copy() for W in model.weights]
    zeros_dW = [np.zeros_like(W) for W in model.weights]
    zeros_db = [np.zeros_like(b) for b in model.bias]
    model._update(zeros_dW, zeros_db)
    for i in range(model.nb_layers):
        np.testing.assert_array_equal(model.weights[i], W_before[i])


def test_update_with_zero_learning_rate_changes_nothing():
    np.random.seed(5)
    model = make_model([3, 1], lr=0.0)
    W_before = [W.copy() for W in model.weights]
    dW = [np.ones_like(W) for W in model.weights]
    db = [np.ones_like(b) for b in model.bias]
    model._update(dW, db)
    for i in range(model.nb_layers):
        np.testing.assert_array_equal(model.weights[i], W_before[i])
