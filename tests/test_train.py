"""End-to-end checks: training on XOR with the example config."""

import csv
from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch.config import load_config
from ml_from_scratch.dataset import split_batch
from ml_from_scratch.model import Model

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
Y = np.array([[0, 1, 1, 0]], dtype=float)


def test_xor_is_learned_with_example_config(tmp_path):
    # Same config, epochs and batch size as ml_from_scratch/main.py.
    model, train_ds, test_ds, epochs = load_config(EXAMPLE_YAML)
    model.train(train_ds, test_ds, epochs, str(tmp_path / "history.csv"))

    pred = model._forward(X)
    np.testing.assert_array_equal((pred > 0.5).astype(float), Y)
    assert model._calc_loss(pred, Y) < 0.01


def test_training_lowers_the_loss(tmp_path):
    model, _, _, _ = load_config(EXAMPLE_YAML)
    before = model._calc_loss(model._forward(X), Y)
    model.train(split_batch(X, Y, 4), [], 50, str(tmp_path / "history.csv"))
    after = model._calc_loss(model._forward(X), Y)
    assert after < before


def test_mini_batch_training_lowers_the_loss(tmp_path):
    # batch_size 2 on 4 points: two parameter updates per epoch.
    model, _, _, _ = load_config(EXAMPLE_YAML)
    before = model._calc_loss(model._forward(X), Y)
    model.train(split_batch(X, Y, 2), [], 50, str(tmp_path / "history.csv"))
    after = model._calc_loss(model._forward(X), Y)
    assert after < before


def test_train_writes_train_loss_history_csv(tmp_path):
    model, _, _, _ = load_config(EXAMPLE_YAML)
    history = tmp_path / "history.csv"
    model.train(split_batch(X, Y, 3), [], 5, str(history))

    rows = list(csv.reader(history.open()))
    assert rows[0] == ["epoch", "train_loss", "lr", "train_s", "total_s", "finished_at"]
    assert [int(r[0]) for r in rows[1:]] == [1, 2, 3, 4, 5]


def test_train_with_test_set_also_logs_test_loss(tmp_path):
    model, _, _, _ = load_config(EXAMPLE_YAML)
    history = tmp_path / "history.csv"
    model.train(split_batch(X, Y, 2), split_batch(X, Y, 2), 3, str(history))

    rows = list(csv.reader(history.open()))
    assert rows[0] == [
        "epoch",
        "train_loss",
        "test_loss",
        "lr",
        "train_s",
        "test_s",
        "total_s",
        "finished_at",
    ]
    assert len(rows) == 4


def test_train_raises_clear_error_on_empty_training_set(tmp_path):
    # val_split close to 1 can leave no training sample: fail with a clear message.
    model, _, _, _ = load_config(EXAMPLE_YAML)
    with pytest.raises(ValueError):
        model.train([], [], 3, str(tmp_path / "history.csv"))


def test_three_class_softmax_model_learns_clusters(tmp_path):
    # Three clusters, one per class, labelled 0, 1, 2 (one-hot targets).
    np.random.seed(0)
    X3 = np.array([[0.0, 0.1, 1.0, 1.1, 0.0, 0.1], [0.0, 0.1, 0.0, 0.1, 1.0, 1.1]])
    labels = np.array([0, 0, 1, 1, 2, 2])
    Y3 = np.eye(3)[:, labels]
    model = Model(2, [(8, "relu"), (3, "softmax")], "categorical_logloss", 0.5, 42)
    before = model._calc_loss(model._forward(X3), Y3)

    model.train(split_batch(X3, Y3, 6), [], 500, str(tmp_path / "history.csv"))

    pred = model._forward(X3)
    assert model._calc_loss(pred, Y3) < before
    np.testing.assert_array_equal(pred.argmax(axis=0), labels)


def test_logged_train_loss_is_the_mean_loss_over_the_epoch(tmp_path):
    # One full-batch epoch: the logged train_loss must equal the loss of the batch
    # (computed before the update), not that loss divided by the batch size.
    model, _, _, _ = load_config(EXAMPLE_YAML)
    before = model._calc_loss(model._forward(X), Y)
    history = tmp_path / "history.csv"

    model.train(split_batch(X, Y, 4), [], 1, str(history))

    rows = list(csv.DictReader(history.open()))
    assert float(rows[0]["train_loss"]) == pytest.approx(before)
