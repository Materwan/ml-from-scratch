"""Tests for dataset loading, validation split and mini-batching."""

import numpy as np
import pytest

from ml_from_scratch.dataset import load_data, make_xor, split_batch, split_val_ds


def test_make_xor_returns_the_four_xor_points():
    X, y = make_xor()
    assert X.shape == (2, 4)
    np.testing.assert_array_equal(y, [[0, 1, 1, 0]])


def test_split_val_ds_puts_the_last_samples_in_validation():
    X = np.arange(8, dtype=float).reshape(2, 4)
    y = np.arange(4, dtype=float).reshape(1, 4)
    X_tr, y_tr, X_val, y_val = split_val_ds(X, y, 0.25)
    assert X_tr.shape == (2, 3)
    assert X_val.shape == (2, 1)
    np.testing.assert_array_equal(X_val, X[:, 3:])
    np.testing.assert_array_equal(y_val, y[:, 3:])


def test_split_batch_keeps_a_smaller_last_batch():
    X, y = make_xor()
    batches = split_batch(X, y, 3)
    assert [xb.shape[-1] for xb, _ in batches] == [3, 1]
    np.testing.assert_array_equal(np.hstack([xb for xb, _ in batches]), X)


def test_split_batch_on_empty_data_is_empty():
    assert split_batch(np.zeros((2, 0)), np.zeros((1, 0)), 3) == []


def test_load_data_xor_without_validation_has_no_test_batches():
    train, test = load_data({"name": "xor", "batch_size": 4, "val_split": 0.0})
    assert len(train) == 1
    assert test == []


def test_load_data_splits_xor_into_train_and_test_batches():
    train, test = load_data({"name": "xor", "batch_size": 1, "val_split": 0.5})
    assert len(train) == 2
    assert len(test) == 2


def test_load_data_loads_npz_from_path(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, X=np.zeros((2, 4)), y=np.zeros((1, 4)))

    train, _ = load_data(
        {"name": "npz", "path": str(path), "batch_size": 4, "val_split": 0.0}
    )
    assert len(train) == 1


def test_load_data_npz_without_path_raises_value_error():
    # The check builds a ValueError but never raises it.
    with pytest.raises(ValueError):
        load_data({"name": "npz", "path": None, "batch_size": 4, "val_split": 0.0})


def test_load_data_rejects_unknown_dataset():
    with pytest.raises(ValueError):
        load_data({"name": "mnist", "batch_size": 4, "val_split": 0.0})


@pytest.mark.parametrize("val_split", [-0.1, 1.0])
def test_load_data_rejects_val_split_outside_0_1(val_split):
    with pytest.raises(ValueError, match="Validation split"):
        load_data({"name": "xor", "batch_size": 4, "val_split": val_split})


def test_load_data_rejects_non_positive_batch_size():
    with pytest.raises(ValueError, match="Batch size"):
        load_data({"name": "xor", "batch_size": 0, "val_split": 0.0})
