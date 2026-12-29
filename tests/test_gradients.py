"""Checks Model.backward gradients against finite differences.

The numerical gradient is computed on calc_loss (the batch-averaged loss),
and serves as the reference for the dW and db returned by backward.
"""

import numpy as np
import pytest

from ml_from_scratch.model import Model

# Shifted away from 0: with zero biases, an input of exactly 0 puts ReLU on its kink,
# where the central-difference gradient and dReLu(0) = 0 disagree.
X = np.array([[0.5, 1.5, 0.5, 1.5], [0.5, 0.5, 1.5, 1.5]], dtype=float)
Y = np.array([[0, 1, 1, 0]], dtype=float)
H = 1e-6
ARCHITECTURES = [[1], [3, 1], [4, 3, 1], [5, 4, 3, 1]]


def make_model(arch, lr=0.1):
    """Hidden layers use ReLU, the output layer sigmoid."""
    layers = [(s, "relu") for s in arch[:-1]] + [(arch[-1], "sigmoid")]
    return Model(2, layers, "binary_crossentropy", lr, rng=np.random.default_rng(0))


def numerical_grads(model, X, Y):
    """Gradients of calc_loss for every parameter, using central differences."""
    dW_num, db_num = [], []
    for params, out in ((model.weights, dW_num), (model.bias, db_num)):
        for layer in params:
            grad = np.zeros_like(layer)
            for idx in np.ndindex(layer.shape):
                orig = layer[idx]
                layer[idx] = orig + H
                loss_plus = model._calc_loss(model._forward(X), Y)
                layer[idx] = orig - H
                loss_minus = model._calc_loss(model._forward(X), Y)
                layer[idx] = orig
                grad[idx] = (loss_plus - loss_minus) / (2 * H)
            out.append(grad)
    return dW_num, db_num


def analytic_grads(model, X, Y):
    y_pred = model._forward(X)
    return model._backward(y_pred, Y)


@pytest.fixture(params=ARCHITECTURES, ids=lambda a: "-".join(map(str, a)))
def model(request):
    return make_model(request.param)


def test_gradient_shapes_match_parameters(model):
    dW, db = analytic_grads(model, X, Y)
    for i in range(model.nb_layers):
        assert dW[i].shape == model.weights[i].shape
        assert db[i].shape == model.bias[i].shape


def test_dW_matches_numerical_gradient(model):
    dW, _ = analytic_grads(model, X, Y)
    dW_num, _ = numerical_grads(model, X, Y)
    for i in range(model.nb_layers):
        np.testing.assert_allclose(
            dW[i], dW_num[i], rtol=1e-4, atol=1e-6, err_msg=f"dW of layer {i}"
        )


def test_db_matches_numerical_gradient(model):
    _, db = analytic_grads(model, X, Y)
    _, db_num = numerical_grads(model, X, Y)
    for i in range(model.nb_layers):
        np.testing.assert_allclose(
            db[i], db_num[i], rtol=1e-4, atol=1e-6, err_msg=f"db of layer {i}"
        )


def test_backward_raises_on_shape_mismatch():
    model = make_model([3, 1])
    y_pred = model._forward(X)
    with pytest.raises(ValueError):
        model._backward(y_pred, Y[:, :2])


def test_backward_raises_when_hidden_activation_has_no_derivative():
    # Sigmoid is only supported in the output layer: it has no hidden-layer derivative here.
    model = Model(2, [(3, "sigmoid"), (1, "sigmoid")], "binary_crossentropy", 0.1, rng=np.random.default_rng(0))
    y_pred = model._forward(X)
    with pytest.raises(ValueError, match="derivate"):
        model._backward(y_pred, Y)


def test_three_output_softmax_model_gradients_match_numerical():
    # Softmax output with categorical cross-entropy: backward's ŷ - y shortcut applies.
    model = Model(2, [(4, "relu"), (3, "softmax")], "sparse_categorical_crossentropy", 0.1, rng=np.random.default_rng(0))
    Y3 = np.array([[0, 1, 2, 1]])  # class indices, shape (1, 4)

    y_pred = model._forward(X)
    assert y_pred.shape == (3, 4)
    np.testing.assert_allclose(y_pred.sum(axis=0), 1.0)

    dW, db = model._backward(y_pred, Y3)
    dW_num, db_num = numerical_grads(model, X, Y3)
    for i in range(model.nb_layers):
        np.testing.assert_allclose(
            dW[i], dW_num[i], rtol=1e-4, atol=1e-6, err_msg=f"dW of layer {i}"
        )
        np.testing.assert_allclose(
            db[i], db_num[i], rtol=1e-4, atol=1e-6, err_msg=f"db of layer {i}"
        )


def test_backward_raises_when_hidden_softmax_has_no_derivative():
    # Softmax is only supported as the output layer, like sigmoid.
    model = Model(2, [(3, "softmax"), (3, "softmax")], "sparse_categorical_crossentropy", 0.1, rng=np.random.default_rng(0))
    Y3 = np.array([[0, 1, 2, 1]])
    y_pred = model._forward(X)
    with pytest.raises(ValueError, match="derivate"):
        model._backward(y_pred, Y3)
