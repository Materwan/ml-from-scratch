from pathlib import Path
import numpy as np


def to_arrays(images: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(m, 28, 28) uint8 images and (m,) labels -> X (784, m) float32, y (1, m) int64."""
    X = images.reshape(len(images), -1).T.astype(np.float32) / 255.0
    X = (X - 0.1307) / 0.3081
    y = targets.astype(np.int64).reshape(1, -1)
    return X, y


def to_npz(path: Path, train: tuple, test: tuple) -> None:
    """Save the train split as X, y and the official test split as X_test, y_test."""
    X, y = to_arrays(*train)
    X_test, y_test = to_arrays(*test)
    np.savez_compressed(path, X=X, y=y, X_test=X_test, y_test=y_test)


def download_mnist(root: Path = Path("data")) -> None:
    import torchvision

    splits = []
    for train in (True, False):
        ds = torchvision.datasets.MNIST(root / "raw", train=train, download=True)
        splits.append((ds.data.numpy(), ds.targets.numpy()))
    to_npz(root / "mnist.npz", *splits)


if __name__ == "__main__":
    download_mnist()
