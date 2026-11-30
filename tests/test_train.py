"""End-to-end checks: training on XOR with the example config."""

from pathlib import Path

import numpy as np

from ml_from_scratch.model import Model

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
Y = np.array([[0, 1, 1, 0]], dtype=float)


def test_xor_is_learned_with_example_config():
    # Same seed and epoch count as ml_from_scratch/main.py.
    np.random.seed(42)
    model = Model.from_yaml(EXAMPLE_YAML)
    model.train(X, Y, 500)

    pred = model._forward(X)
    np.testing.assert_array_equal((pred > 0.5).astype(float), Y)
    assert model._calc_loss(pred, Y) < 0.01


def test_training_lowers_the_loss():
    np.random.seed(0)
    model = Model.from_yaml(EXAMPLE_YAML)
    before = model._calc_loss(model._forward(X), Y)
    model.train(X, Y, 50)
    after = model._calc_loss(model._forward(X), Y)
    assert after < before


def test_three_class_softmax_model_learns_clusters():
    # Three clusters, one per class, labelled 0, 1, 2 (one-hot targets).
    np.random.seed(0)
    X3 = np.array([[0.0, 0.1, 1.0, 1.1, 0.0, 0.1], [0.0, 0.1, 0.0, 0.1, 1.0, 1.1]])
    labels = np.array([0, 0, 1, 1, 2, 2])
    Y3 = np.eye(3)[:, labels]
    model = Model(2, [(8, "relu"), (3, "softmax")], "categorical_logloss", 0.5)
    before = model._calc_loss(model._forward(X3), Y3)

    model.train(X3, Y3, 500)

    pred = model._forward(X3)
    assert model._calc_loss(pred, Y3) < before
    np.testing.assert_array_equal(pred.argmax(axis=0), labels)
