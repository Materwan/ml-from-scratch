"""Tests for the multi-class generator, the per-epoch shuffle and accuracy."""

import numpy as np
import pytest

from ml_from_scratch.dataset import make_clusters, shuffle_batches, split_batch
from ml_from_scratch.model import Model


def test_make_clusters_has_three_balanced_classes():
    X, y = make_clusters(n_per_class=10)
    assert X.shape == (2, 30)
    assert y.shape == (1, 30)
    np.testing.assert_array_equal(np.bincount(y[0].astype(int)), [10, 10, 10])


def test_make_clusters_is_mixed_so_every_split_has_all_classes():
    _, y = make_clusters(n_per_class=100)
    tail = y[0, -30:].astype(int)  # the last 30 samples, as a validation split would take
    assert len(set(tail)) == 3


def test_shuffle_keeps_samples_and_batch_size():
    X, y = make_clusters(n_per_class=20)
    ds = split_batch(X, y, 16)
    shuffled = shuffle_batches(ds, seed=1, epoch=0)
    assert [b[0].shape[-1] for b in shuffled] == [b[0].shape[-1] for b in ds]
    X2 = np.concatenate([b[0] for b in shuffled], axis=-1)
    y2 = np.concatenate([b[1] for b in shuffled], axis=-1)
    assert sorted(map(tuple, X2.T)) == sorted(map(tuple, X.T))
    assert X2.shape == X.shape
    # each sample keeps its own label
    assert sorted(zip(map(tuple, X.T), y[0])) == sorted(zip(map(tuple, X2.T), y2[0]))


def test_shuffle_is_reproducible_and_changes_with_epoch():
    X, y = make_clusters(n_per_class=20)
    ds = split_batch(X, y, 16)
    a = shuffle_batches(ds, seed=3, epoch=5)
    b = shuffle_batches(ds, seed=3, epoch=5)
    c = shuffle_batches(ds, seed=3, epoch=6)
    np.testing.assert_array_equal(np.concatenate([x for x, _ in a], -1),
                                  np.concatenate([x for x, _ in b], -1))
    assert not np.array_equal(np.concatenate([x for x, _ in a], -1),
                              np.concatenate([x for x, _ in c], -1))


def test_shuffle_of_empty_dataset_is_empty():
    assert shuffle_batches([], seed=0, epoch=0) == []


def test_accuracy_binary_threshold_at_half():
    model = Model(1, [(1, "sigmoid")], "binary_crossentropy", 0.1, rng=np.random.default_rng(0))
    model.weights[0][:] = 1.0
    model.bias[0][:] = 0.0
    X = np.array([[-2.0, 2.0, 3.0, -1.0]])  # sigmoid > 0.5 for the positive inputs
    y = np.array([[0.0, 1.0, 0.0, 0.0]])    # third sample is wrong
    assert model.accuracy(split_batch(X, y, 4)) == 0.75


def test_accuracy_softmax_is_argmax():
    model = Model(2, [(3, "softmax")], "sparse_categorical_crossentropy", 0.1, rng=np.random.default_rng(0))
    model.weights[0][:] = 0.0
    model.bias[0][:] = np.array([[0.0], [1.0], [2.0]])  # always predicts class 2
    X = np.zeros((2, 4))
    y = np.array([[2, 0, 2, 1]])
    assert model.accuracy(split_batch(X, y, 2)) == 0.5


def test_accuracy_softmax_rejects_non_integer_or_out_of_range_labels():
    model = Model(2, [(3, "softmax")], "sparse_categorical_crossentropy", 0.1, rng=np.random.default_rng(0))
    X = np.zeros((2, 2))
    with pytest.raises(ValueError, match="integer"):
        model.accuracy(split_batch(X, np.array([[0.0, 1.0]]), 2))
    with pytest.raises(ValueError, match=r"\[0, 3\)"):
        model.accuracy(split_batch(X, np.array([[0, 3]]), 2))
