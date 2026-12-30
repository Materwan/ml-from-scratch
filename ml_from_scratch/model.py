import numpy as np
import csv, yaml, time, os, shutil
from pathlib import Path
from .dataset import Dataset, shuffle_batches
from .log import init_log, write_head, write_line, now
from .config import load_config, copy_config
from typing import List, Tuple, Dict, Callable, Any
from tqdm import trange


def _replace_with_retry(src, dst, tries: int = 10):
    for i in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 * (i + 1))


def ReLu(x: np.ndarray) -> np.ndarray:
    return x * (x > 0)


def dReLu(x: np.ndarray) -> np.ndarray:
    return 1.0 * (x > 0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - x.max(axis=0))
    return e_x / e_x.sum(axis=0)


def _check_same_shape(y_pred: np.ndarray, y_true: np.ndarray):
    if y_pred.shape != y_true.shape:
        raise ValueError(
            "Shape not equal: y_pred shape must be equal to y_true shape, "
            f"but got : y_pred shape : {y_pred.shape} != y_true shape : {y_true.shape}."
        )


def binary_crossentropy(y_pred: np.ndarray, y_true: np.ndarray):
    """From logits."""
    _check_same_shape(y_pred, y_true)

    eps = 1e-7
    p = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1]

    return -(1 / m) * np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def _class_labels(y_true: np.ndarray, n_classes: int) -> np.ndarray:
    """Flatten integer class indices from y_true (1, m) to shape (m,), each in [0, n_classes)."""
    if not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError(
            f"y_true must hold integer class labels, got dtype {y_true.dtype}."
        )
    labels = y_true.reshape(-1)
    if labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError(
            f"class labels must be in [0, {n_classes}), "
            f"got values in [{labels.min()}, {labels.max()}]."
        )
    return labels


def _sparse_to_one_hot(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    labels = _class_labels(y_true, y_pred.shape[0])
    return np.eye(y_pred.shape[0])[labels].T


def sparse_categorical_crossentropy(y_pred: np.ndarray, y_true: np.ndarray):
    """From logits. y_true holds class indices, shape (1, m)."""
    if y_true.shape != (1, y_pred.shape[1]):
        raise ValueError(
            f"y_true must be class indices of shape (1, {y_pred.shape[1]}), "
            f"got {y_true.shape}."
        )

    eps = 1e-7
    p = np.clip(y_pred, eps, 1 - eps)
    m = y_pred.shape[1]
    labels = _class_labels(y_true, y_pred.shape[0])

    return -(1 / m) * np.sum(np.log(p[labels, np.arange(m)]))


ACTIVATIONS = {"relu": ReLu, "sigmoid": sigmoid, "softmax": softmax}
ACTIVATION_DERIVATIVES = {"relu": dReLu}
LOSSES: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "binary_crossentropy": binary_crossentropy,
    "sparse_categorical_crossentropy": sparse_categorical_crossentropy,
}


class Model:

    def __init__(
        self,
        input_size: int,
        layers: List[Tuple[int, str]],
        loss: str,
        learning_rate: float,
        rng: np.random.Generator | None = None,
    ):
        rng = np.random.default_rng() if rng is None else rng
        for i in range(len(layers)):
            if ACTIVATIONS.get(layers[i][1]) is None:
                raise ValueError(
                    f"The {i}th activation does not exist : "
                    f'got "{layers[i][1]}", excpected in '
                    f'[{" ".join(ACTIVATIONS.keys())}]'
                )
        if layers[-1][1] == "relu":
            raise ValueError(
                "The model does not accept relu as activation of the last layer."
            )
        if layers[-1][1] == "softmax" and loss != "sparse_categorical_crossentropy":
            raise ValueError(
                "Activation 'softmax' for last layer "
                "is only compatible with sparse_categorical_crossentropy loss."
            )
        if layers[-1][1] == "sigmoid" and loss != "binary_crossentropy":
            raise ValueError(
                "Activation 'sigmoid' for last layer "
                "is only compatible with binary_crossentropy loss."
            )

        self.input_size = input_size
        self.layers = layers
        self.nb_layers = len(layers)
        self.loss_name = loss
        self.loss = LOSSES.get(loss)
        if self.loss is None:
            raise ValueError(
                f'Given loss not found: got "{loss}", '
                f'expected in [{" ".join(LOSSES.keys())}].'
            )
        self.lr = learning_rate

        self.weights: List[np.ndarray] = [
            rng.standard_normal((layers[0][0], input_size)) * np.sqrt(2 / input_size)
        ]
        self.bias: List[np.ndarray] = [np.zeros(shape=(layers[0][0], 1))]
        self.activation_fn: List[str] = [layers[0][1]]

        self.outputs: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        self.activations: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        self.last_in: np.ndarray = np.ndarray(0)

        for i in range(1, len(layers)):

            self.weights.append(
                rng.standard_normal((layers[i][0], layers[i - 1][0]))
                * np.sqrt(2 / layers[i - 1][0])
            )
            self.bias.append(np.zeros(shape=(layers[i][0], 1)))
            self.activation_fn.append(layers[i][1])

    @staticmethod
    def from_conf(data: Dict, rng: np.random.Generator | None = None) -> Model:

        input_size = data["input_size"]
        loss = data["loss"]
        learning_rate = data["learning_rate"]
        layers = []

        for layer in data["layers"]:
            layers.append((layer["size"], layer["activation"]))

        return Model(
            input_size=input_size,
            layers=layers,
            loss=loss,
            learning_rate=learning_rate,
            rng=rng,
        )

    def _forward(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] != self.input_size:
            raise ValueError(
                f"Bad input : expected shape : ({self.input_size}, None), got {X.shape}."
            )

        self.last_in = X
        a = X
        for i in range(self.nb_layers):
            self.outputs[i] = np.matmul(self.weights[i], a) + self.bias[i]
            self.activations[i] = ACTIVATIONS[self.activation_fn[i]](self.outputs[i])
            a = self.activations[i]

        return a

    def _calc_loss(self, y_pred: np.ndarray, y_true: np.ndarray):
        return self.loss(y_pred, y_true)

    def _backward(
        self, y_pred: np.ndarray, y_true: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        if self.loss_name == "sparse_categorical_crossentropy":
            y_true = _sparse_to_one_hot(y_pred, y_true)
        if y_pred.shape != y_true.shape:
            raise ValueError(
                "Shape not equal: y_pred shape must be equal to y_true shape, "
                f"but got : y_pred shape : {y_pred.shape} != y_true shape : {y_true.shape}."
            )

        dW: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        db: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers

        # Output layer (sigmoid + binary cross-entropy collapse to ŷ - y), averaged over the batch.
        dZ = (y_pred - y_true) / y_true.shape[1]

        for i in reversed(range(self.nb_layers)):
            prev = self.last_in if i == 0 else self.activations[i - 1]
            dW[i] = np.matmul(dZ, np.transpose(prev))
            db[i] = dZ.sum(axis=1, keepdims=True)

            if i > 0:
                name = self.activation_fn[i - 1]
                if ACTIVATION_DERIVATIVES.get(name) is None:
                    raise ValueError(
                        "The activation function don't have derivate or does not exist "
                        f"got {name}, expected in [{' '.join(ACTIVATION_DERIVATIVES.keys())}]"
                    )
                dZ = np.multiply(
                    np.matmul(np.transpose(self.weights[i]), dZ),
                    ACTIVATION_DERIVATIVES[name](self.outputs[i - 1]),
                )

        return dW, db

    def _update(self, dW: List[np.ndarray], db: List[np.ndarray]):

        for i in range(self.nb_layers):

            self.weights[i] = self.weights[i] - dW[i] * self.lr
            self.bias[i] = self.bias[i] - db[i] * self.lr

    def _train_epoch(self, ds: Dataset) -> float:
        weighted_loss = 0.0
        samples = 0

        for _X, _y in ds:
            n = _y.shape[-1]

            y_pred = self._forward(_X)
            weighted_loss += self._calc_loss(y_pred=y_pred, y_true=_y) * n
            dW, db = self._backward(y_pred=y_pred, y_true=_y)
            self._update(dW, db)

            samples += n

        return weighted_loss / samples

    def _evaluate(self, ds: Dataset) -> float:
        weighted_loss = 0.0
        samples = 0

        for _X, _y in ds:
            n = _y.shape[-1]

            y_pred = self._forward(_X)
            weighted_loss += self._calc_loss(y_pred=y_pred, y_true=_y) * n

            samples += n

        return weighted_loss / samples

    def accuracy(self, ds: Dataset) -> float:
        """Share of correct predictions: threshold 0.5 for one output, argmax otherwise."""
        correct = 0
        samples = 0
        for _X, _y in ds:
            y_pred = self._forward(_X)
            if y_pred.shape[0] == 1:
                hit = (y_pred >= 0.5) == (_y >= 0.5)
            else:
                hit = np.argmax(y_pred, axis=0) == _class_labels(_y, y_pred.shape[0])
            correct += int(np.sum(hit))
            samples += _y.shape[-1]
        return correct / samples

    def params(self) -> Dict[str, np.ndarray]:
        res = {}
        for i in range(self.nb_layers):
            res[f"W{i}"] = self.weights[i]
            res[f"b{i}"] = self.bias[i]
        return res

    def _save_checkpoint(self, path: str, **meta):
        tmp = str(path) + ".tmp.npz"
        np.savez(tmp, **meta, **self.params())
        _replace_with_retry(tmp, path)

    def train(
        self,
        train_ds: Dataset,
        test_ds: Dataset,
        epochs: int,
        run_dir: Path,
        seed: int | None = None,
    ):
        if len(train_ds) == 0:
            raise ValueError("Train dataset is empty.")

        best = float("inf")
        last: Dict[str, Any] = {}
        epoch_ds = train_ds

        with open(run_dir / "history.csv", "w") as file:
            writer = csv.writer(file, lineterminator="\n")
            headers = ["epoch", "train_loss", "lr", "train_s", "total_s", "finished_at"]
            if test_ds:
                headers += ["test_loss", "test_s", "test_acc"]
            write_head(writer, headers)

            tr = trange(epochs)
            start_total = time.time()
            for epoch in tr:

                start = time.time()
                if seed is not None:
                    epoch_ds = shuffle_batches(train_ds, seed, epoch)
                train_loss = self._train_epoch(epoch_ds)
                train_s = time.time() - start

                metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "lr": self.lr,
                    "train_s": train_s,
                }
                last = {"epoch": epoch + 1, "train_loss": train_loss}

                if test_ds:
                    start = time.time()
                    test_loss = self._evaluate(test_ds)
                    test_acc = self.accuracy(test_ds)
                    test_s = time.time() - start

                    metrics.update(
                        {"test_loss": test_loss, "test_s": test_s, "test_acc": test_acc}
                    )
                    last["test_loss"] = test_loss
                    score = test_loss
                else:
                    score = train_loss

                metrics.update(
                    {"total_s": time.time() - start_total, "finished_at": now(True)}
                )

                if score < best - 1e-6:
                    best = score
                    self._save_checkpoint(run_dir / "best.npz", **last)

                write_line(writer, metrics)

                tr.set_description("Epoch %i" % (epoch + 1))
                if test_ds:
                    tr.set_postfix(loss=train_loss, test_loss=test_loss)
                else:
                    tr.set_postfix(loss=train_loss)

        if last:
            self._save_checkpoint(run_dir / "last.npz", **last)


def load_checkpoint(run_dir: Path, name: str = "best.npz") -> Tuple[Model, int, float]:
    with open(run_dir / "config.yaml") as file:
        cfg = yaml.safe_load(file)
    model = Model.from_conf(cfg["model"])

    with np.load(run_dir / name) as ckpt:
        epoch = int(ckpt["epoch"])
        key = "test_loss" if "test_loss" in ckpt.files else "train_loss"
        loss = float(ckpt[key])

        for layer in range(model.nb_layers):
            model.weights[layer] = ckpt[f"W{layer}"]
            model.bias[layer] = ckpt[f"b{layer}"]

    return model, epoch, loss


def run_scratch(config_file: str) -> Path:
    data, train_ds, test_ds, epoch, seed = load_config(config_file)

    model = Model.from_conf(data["model"], rng=np.random.default_rng(seed))

    run_dir = init_log(numpy=__import__("numpy").__version__)
    copy_config(config_file, run_dir / "config.yaml")

    try:
        model.train(train_ds, test_ds, epoch, run_dir, seed=seed)
        print(f"accuracy: train {model.accuracy(train_ds):.4f}", end="")
        if test_ds:
            print(f", validation {model.accuracy(test_ds):.4f}", end="")
        print()
    except Exception as e:
        shutil.rmtree(run_dir)
        raise e

    print(f"Log write at {run_dir}")
    return run_dir
