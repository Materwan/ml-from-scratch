"""Tests for the activation functions (ReLu, dReLu, sigmoid, softmax)."""

import numpy as np
import pytest

from ml_from_scratch.model import ReLu, dReLu, sigmoid, softmax


@pytest.mark.parametrize("x, expected", [(-2.0, 0), (-1e-9, 0), (0.0, 0), (3.5, 3.5)])
def test_relu_scalar(x, expected):
    assert ReLu(x) == expected


@pytest.mark.parametrize("x, expected", [(-2.0, 0), (-1e-9, 0), (0.0, 0), (3.5, 1)])
def test_drelu_scalar(x, expected):
    assert dReLu(x) == expected


def test_relu_on_array_keeps_floats_and_negative_first_element():
    # Regression: np.vectorize without otypes truncated activations to integers
    # when the first element was negative.
    out = ReLu(np.array([[-0.5, 1.25], [0.3, 2.75]]))
    np.testing.assert_allclose(out, [[0.0, 1.25], [0.3, 2.75]])
    assert np.issubdtype(out.dtype, np.floating)


def test_sigmoid_zero_is_one_half():
    assert sigmoid(0.0) == pytest.approx(0.5)


def test_sigmoid_is_symmetric():
    x = np.array([-3.0, -0.5, 0.7, 4.0])
    np.testing.assert_allclose(sigmoid(x) + sigmoid(-x), 1.0)


def test_sigmoid_values_in_open_unit_interval():
    x = np.linspace(-10, 10, 101)
    y = sigmoid(x)
    assert np.all(y > 0) and np.all(y < 1)


def test_softmax_columns_sum_to_one():
    x = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.0]])
    np.testing.assert_allclose(softmax(x).sum(axis=0), [1.0, 1.0])


def test_softmax_is_stable_for_large_inputs():
    # Without subtracting the column max, exp(1000) overflows to inf.
    out = softmax(np.array([[1000.0], [1000.0]]))
    np.testing.assert_allclose(out, [[0.5], [0.5]])
