from pathlib import Path
import numpy as np
import torchvision


def download_mnist() -> None:
    root = Path("data")
    ds = torchvision.datasets.MNIST(root / "raw", train=True, download=True)
    X = ds.data.numpy().reshape(len(ds), -1).T
    X = X.astype(np.float32) / 255.0
    X = (X - 0.1307) / 0.3081
    y = ds.targets.numpy().astype(np.int64).reshape(1, -1)
    np.savez_compressed(root / "mnist.npz", X=X, y=y)


if __name__ == "__main__":

    download_mnist()
