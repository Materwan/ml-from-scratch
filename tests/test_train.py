"""End-to-end checks: training on XOR with the example config."""

import csv
from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch.config import copy_config, load_config
from ml_from_scratch.dataset import split_batch
from ml_from_scratch.model import Model, load_checkpoint

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")
X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
Y = np.array([[0, 1, 1, 0]], dtype=float)


def example_model() -> Model:
    data, _, _, _, seed = load_config(EXAMPLE_YAML)
    return Model.from_conf(data["model"], rng=np.random.default_rng(seed))


def test_xor_is_learned_with_example_config(tmp_path):
    # Same config, epochs and batch size as ml_from_scratch/main.py.
    data, train_ds, test_ds, epochs, seed = load_config(EXAMPLE_YAML)
    model = Model.from_conf(data["model"], rng=np.random.default_rng(seed))
    model.train(train_ds, test_ds, epochs, tmp_path)

    pred = model._forward(X)
    np.testing.assert_array_equal((pred > 0.5).astype(float), Y)
    assert model._calc_loss(pred, Y) < 0.01


def test_training_lowers_the_loss(tmp_path):
    model = example_model()
    before = model._calc_loss(model._forward(X), Y)
    model.train(split_batch(X, Y, 4), [], 50, tmp_path)
    after = model._calc_loss(model._forward(X), Y)
    assert after < before


def test_mini_batch_training_lowers_the_loss(tmp_path):
    # batch_size 2 on 4 points: two parameter updates per epoch.
    model = example_model()
    before = model._calc_loss(model._forward(X), Y)
    model.train(split_batch(X, Y, 2), [], 50, tmp_path)
    after = model._calc_loss(model._forward(X), Y)
    assert after < before


def test_train_writes_train_loss_history_csv(tmp_path):
    model = example_model()
    history = tmp_path / "history.csv"
    model.train(split_batch(X, Y, 3), [], 5, tmp_path)

    rows = list(csv.reader(history.open()))
    assert rows[0] == ["epoch", "train_loss", "lr", "train_s", "total_s", "finished_at"]
    assert [int(r[0]) for r in rows[1:]] == [1, 2, 3, 4, 5]


def test_train_with_test_set_also_logs_test_loss(tmp_path):
    model = example_model()
    history = tmp_path / "history.csv"
    model.train(split_batch(X, Y, 2), split_batch(X, Y, 2), 3, tmp_path)

    rows = list(csv.reader(history.open()))
    assert rows[0] == [
        "epoch",
        "train_loss",
        "test_loss",
        "lr",
        "train_s",
        "test_s",
        "test_acc",
        "total_s",
        "finished_at",
    ]
    assert len(rows) == 4


def test_train_raises_clear_error_on_empty_training_set(tmp_path):
    # val_split close to 1 can leave no training sample: fail with a clear message.
    model = example_model()
    with pytest.raises(ValueError):
        model.train([], [], 3, tmp_path)


def test_three_class_softmax_model_learns_clusters(tmp_path):
    # Three clusters, one per class, labelled 0, 1, 2 (class indices).
    X3 = np.array([[0.0, 0.1, 1.0, 1.1, 0.0, 0.1], [0.0, 0.1, 0.0, 0.1, 1.0, 1.1]])
    labels = np.array([0, 0, 1, 1, 2, 2])
    Y3 = labels.reshape(1, -1)
    model = Model(
        2,
        [(8, "relu"), (3, "softmax")],
        "sparse_categorical_crossentropy",
        0.5,
        rng=np.random.default_rng(0),
    )
    before = model._calc_loss(model._forward(X3), Y3)

    model.train(split_batch(X3, Y3, 6), [], 500, tmp_path)

    pred = model._forward(X3)
    assert model._calc_loss(pred, Y3) < before
    np.testing.assert_array_equal(pred.argmax(axis=0), labels)


def test_logged_train_loss_is_the_mean_loss_over_the_epoch(tmp_path):
    # One full-batch epoch: the logged train_loss must equal the loss of the batch
    # (computed before the update), not that loss divided by the batch size.
    model = example_model()
    before = model._calc_loss(model._forward(X), Y)
    history = tmp_path / "history.csv"

    model.train(split_batch(X, Y, 4), [], 1, tmp_path)

    rows = list(csv.DictReader(history.open()))
    assert float(rows[0]["train_loss"]) == pytest.approx(before)


def test_last_checkpoint_holds_the_final_weights(tmp_path):
    model = example_model()
    model.train(split_batch(X, Y, 4), [], 3, tmp_path)
    copy_config(EXAMPLE_YAML, tmp_path / "config.yaml")

    loaded, epoch, _ = load_checkpoint(tmp_path, "last.npz")
    assert epoch == 3
    np.testing.assert_array_equal(loaded.weights[0], model.weights[0])
    np.testing.assert_array_equal(loaded.bias[1], model.bias[1])


def test_best_checkpoint_without_test_set_tracks_train_loss(tmp_path):
    model = example_model()
    model.train(split_batch(X, Y, 4), [], 20, tmp_path)
    copy_config(EXAMPLE_YAML, tmp_path / "config.yaml")

    losses = [float(r["train_loss"]) for r in csv.DictReader((tmp_path / "history.csv").open())]
    _, epoch, loss = load_checkpoint(tmp_path)
    assert loss == pytest.approx(min(losses), abs=1e-6)
    assert epoch == losses.index(min(losses)) + 1


def test_best_checkpoint_with_test_set_tracks_test_loss(tmp_path):
    model = example_model()
    model.train(split_batch(X, Y, 2), split_batch(X, Y, 2), 20, tmp_path)
    copy_config(EXAMPLE_YAML, tmp_path / "config.yaml")

    rows = list(csv.DictReader((tmp_path / "history.csv").open()))
    test_losses = [float(r["test_loss"]) for r in rows]
    _, epoch, loss = load_checkpoint(tmp_path)
    assert loss == pytest.approx(min(test_losses), abs=1e-6)
    assert epoch == test_losses.index(min(test_losses)) + 1


def test_best_checkpoint_weights_reproduce_the_recorded_test_loss(tmp_path):
    model = example_model()
    test_ds = split_batch(X, Y, 2)
    model.train(split_batch(X, Y, 2), test_ds, 20, tmp_path)
    copy_config(EXAMPLE_YAML, tmp_path / "config.yaml")

    loaded, _, loss = load_checkpoint(tmp_path)
    assert loaded._evaluate(test_ds) == pytest.approx(loss, abs=1e-6)


def test_load_checkpoint_reads_a_test_loss_of_zero(tmp_path):
    # A test loss of exactly 0.0 must not fall back to train_loss.
    model = example_model()
    copy_config(EXAMPLE_YAML, tmp_path / "config.yaml")
    np.savez(tmp_path / "best.npz", epoch=1, test_loss=0.0, train_loss=0.5, **model.params())

    _, _, loss = load_checkpoint(tmp_path)
    assert loss == 0.0


def test_checkpoints_leave_no_temporary_file(tmp_path):
    model = example_model()
    model.train(split_batch(X, Y, 2), split_batch(X, Y, 2), 3, tmp_path)

    assert list(tmp_path.glob("*.tmp.npz")) == []


def test_train_with_zero_epochs_writes_no_checkpoint(tmp_path):
    model = example_model()
    model.train(split_batch(X, Y, 4), split_batch(X, Y, 2), 0, tmp_path)

    assert not (tmp_path / "last.npz").exists()
    assert not (tmp_path / "best.npz").exists()
    rows = list(csv.reader((tmp_path / "history.csv").open()))
    assert len(rows) == 1


def test_train_with_test_set_logs_accuracy_matching_the_final_model(tmp_path):
    model = example_model()
    test_ds = split_batch(X, Y, 2)
    model.train(split_batch(X, Y, 2), test_ds, 3, tmp_path)

    rows = list(csv.DictReader((tmp_path / "history.csv").open()))
    assert float(rows[-1]["test_acc"]) == pytest.approx(model.accuracy(test_ds))
    assert all(0.0 <= float(r["test_acc"]) <= 1.0 for r in rows)
