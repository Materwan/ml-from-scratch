import numpy as np
from typing import Tuple, Dict, Callable, List, Any

Dataset = List[Tuple[np.ndarray, np.ndarray]]


def make_xor() -> Tuple[np.ndarray, np.ndarray]:
    X = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    y = np.array([[0.0, 1.0, 1.0, 0.0]])
    return X, y


def from_npz(path: str) -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["X"], d["y"]


SOURCES: Dict[str, Callable[[Any], Tuple[np.ndarray, np.ndarray]]] = {
    "xor": make_xor,
    "npz": from_npz,
}


def split_val_ds(
    X: np.ndarray, y: np.ndarray, val_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = X.shape[-1]
    train_size = 1 - val_size
    train_sample = int(size * train_size)
    return (
        X[:, :train_sample],
        y[:, :train_sample],
        X[:, train_sample:],
        y[:, train_sample:],
    )


def chunk_by_size(arr: np.ndarray, n: int, axis: int = -1) -> List[np.ndarray]:
    size = arr.shape[axis]
    indices = list(range(n, size, n))
    return np.split(arr, indices, axis=axis)


def split_batch(X: np.ndarray, y: np.ndarray, batch_size: int) -> Dataset:
    if X.size == 0:
        return []
    return list(zip(chunk_by_size(X, batch_size), chunk_by_size(y, batch_size)))


def load_data(
    data: Any,
) -> Tuple[Dataset, Dataset]:
    name = data["name"]
    val_split = data["val_split"]
    batch_size = data["batch_size"]

    if name not in SOURCES:
        raise ValueError(
            f"Unknow dataset : {name!r} " f"(disponibles : {', '.join(SOURCES)})"
        )
    if not (0 <= val_split < 1):
        raise ValueError(f"Validation split must be between 0 and 1, got {val_split}.")
    if batch_size <= 0:
        raise ValueError(f"Batch size must be positive number, got {batch_size}.")
    if name == "npz" and not data.get("path"):
        raise ValueError(f"'npz' dataset excpect 'path', got None.")

    if name == "npz":
        X, y = SOURCES[name](data.get("path"))
    else:
        X, y = SOURCES[name]()

    if X.ndim != 2 or y.shape[-1] != X.shape[-1]:
        raise ValueError(f"Incompatible shape : X {X.shape}, y {y.shape}")

    X, y = X.astype(np.float64), y.astype(np.float64)

    X_train, y_train, X_test, y_test = split_val_ds(X, y, val_split)

    return (
        split_batch(X_train, y_train, batch_size),
        split_batch(X_test, y_test, batch_size),
    )
