"""End-to-end checks: training on XOR with the example config."""

from pathlib import Path

import numpy as np

from ml_from_scratch.model import Model
from ml_from_scratch.train import train

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
Y = np.array([[0, 1, 1, 0]], dtype=float)


def test_xor_is_learned_with_example_config():
    # Same seed and epoch count as ml_from_scratch/main.py.
    np.random.seed(42)
    model = Model.from_yaml(EXAMPLE_YAML)
    train(model, X, Y, 500)

    pred = model.forward(X)
    np.testing.assert_array_equal((pred > 0.5).astype(float), Y)
    assert model.calc_loss(pred, Y) < 0.01


def test_training_lowers_the_loss():
    np.random.seed(0)
    model = Model.from_yaml(EXAMPLE_YAML)
    before = model.calc_loss(model.forward(X), Y)
    train(model, X, Y, 50)
    after = model.calc_loss(model.forward(X), Y)
    assert after < before
