import numpy as np

from benchmarks.data import to_arrays, to_npz


def fake_split(m, seed):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(m, 28, 28), dtype=np.uint8)
    labels = rng.integers(0, 10, size=m, dtype=np.uint8)
    return images, labels


def test_to_arrays_shapes_and_dtypes():
    images, labels = fake_split(5, 0)
    X, y = to_arrays(images, labels)
    assert X.shape == (784, 5)
    assert X.dtype == np.float32
    assert y.shape == (1, 5)
    assert y.dtype == np.int64
    assert np.array_equal(y[0], labels)


def test_to_arrays_normalises_like_mnist():
    images = np.full((1, 28, 28), 255, dtype=np.uint8)
    X, _ = to_arrays(images, np.array([3], dtype=np.uint8))
    assert np.allclose(X, (1.0 - 0.1307) / 0.3081, atol=1e-5)


def test_to_npz_writes_train_and_test_splits(tmp_path):
    path = tmp_path / "mnist.npz"
    to_npz(path, fake_split(6, 1), fake_split(4, 2))
    with np.load(path) as d:
        assert set(d.files) == {"X", "y", "X_test", "y_test"}
        assert d["X"].shape == (784, 6) and d["X"].dtype == np.float32
        assert d["y"].shape == (1, 6) and d["y"].dtype == np.int64
        assert d["X_test"].shape == (784, 4) and d["X_test"].dtype == np.float32
        assert d["y_test"].shape == (1, 4) and d["y_test"].dtype == np.int64
