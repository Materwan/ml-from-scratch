import numpy as np
import os
import csv
import yaml
import datetime
from typing import List, Tuple, Dict, Callable, Optional, Any
from tqdm import trange

RUNS_DIR = "runs/"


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


def logloss(y_pred: np.ndarray, y_true: np.ndarray):
    _check_same_shape(y_pred, y_true)

    eps = 1e-7
    p = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1]

    return -(1 / m) * np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def categorical_logloss(y_pred: np.ndarray, y_true: np.ndarray):
    _check_same_shape(y_pred, y_true)

    eps = 1e-7
    p = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1]

    return -(1 / m) * np.sum(y_true * np.log(p))


ACTIVATIONS = {"relu": ReLu, "sigmoid": sigmoid, "softmax": softmax}
ACTIVATION_DERIVATIVES = {"relu": dReLu}
LOSSES: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "logloss": logloss,
    "categorical_logloss": categorical_logloss,
}


def chunk_by_size(arr: np.ndarray, n: int, axis: int = -1) -> List[np.ndarray]:
    size = arr.shape[axis]
    indices = list(range(n, size, n))
    return np.split(arr, indices, axis=axis)


class Model:

    def __init__(
        self,
        input_size: int,
        layers: List[Tuple[int, str]],
        loss: str,
        learning_rate: float,
        seed: Optional[int] = None,
    ):
        if any([type(layers[i][0]) != int for i in range(len(layers))]):
            raise ValueError("Layer sizes must be int.")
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
        if layers[-1][1] == "softmax" and loss != "categorical_logloss":
            raise ValueError(
                "Activation 'softmax' for last layer "
                "is only compatible with cross-entropy loss."
            )
        if layers[-1][1] == "sigmoid" and loss != "logloss":
            raise ValueError(
                "Activation 'sigmoid' for last layer "
                "is only compatible with cross log loss."
            )

        if seed is not None:
            self.seed = seed
        else:
            self.seed = 42
        np.random.seed(self.seed)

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
            np.random.randn(layers[0][0], input_size) * np.sqrt(2 / input_size)
        ]
        self.bias: List[np.ndarray] = [
            np.random.randn(layers[0][0], 1) * np.sqrt(2 / input_size)
        ]
        self.activation_fn: List[str] = [layers[0][1]]

        self.outputs: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        self.activations: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        self.last_in: np.ndarray = np.ndarray(0)

        for i in range(1, len(layers)):

            self.weights.append(
                np.random.randn(layers[i][0], layers[i - 1][0])
                * np.sqrt(2 / layers[i - 1][0])
            )
            self.bias.append(
                np.random.randn(layers[i][0], 1) * np.sqrt(2 / layers[i - 1][0])
            )
            self.activation_fn.append(layers[i][1])

    @staticmethod
    def from_yaml(file_path: str) -> Model:

        with open(file_path, "r") as file:
            data = yaml.load(file, Loader=yaml.FullLoader)

        model = data["model"]
        input_size = model["input_size"]
        loss = model["loss"]
        learning_rate = model["learning_rate"]
        seed = data.get("seed")
        layers = []

        for layer in model["layers"]:
            layers.append((layer["size"], layer["activation"]))

        return Model(
            input_size=input_size,
            layers=layers,
            loss=loss,
            learning_rate=learning_rate,
            seed=seed,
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

    def log_run(self, history: Dict[str, List[Any]], epoch: int, batch_size: int):

        if not os.path.isdir(RUNS_DIR):
            os.mkdir(RUNS_DIR)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%H.%M.%SZ")

        run_dir = os.path.join(RUNS_DIR, timestamp)
        run_history = os.path.join(run_dir, "history.csv")
        run_config = os.path.join(run_dir, "config.yaml")

        os.mkdir(run_dir)

        try:
            run_data: Dict[str, Any] = {
                "model": {
                    "input_size": self.input_size,
                    "loss": self.loss_name,
                    "learning_rate": self.lr,
                    "layers": [
                        {"size": layer[0], "activation": layer[1]}
                        for layer in self.layers
                    ],
                },
                "epoch": epoch,
                "batch_size": batch_size,
            }
            if self.seed is not None:
                run_data["seed"] = self.seed

            with open(run_config, "w") as file:
                yaml.dump(run_data, file)

            values = zip(list(range(1, epoch + 1)), *history.values())

            with open(run_history, "w") as file:
                writer = csv.writer(file, lineterminator="\n")

                writer.writerow(["epoch"] + list(history.keys()))

                writer.writerows(values)

            print(f"Log write at {run_dir}")
        except Exception:
            if os.path.exists(run_dir):
                os.rmdir(run_dir)

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epoch: int,
        batch_size: Optional[int] = None,
    ) -> Dict[str, List[Any]]:

        batch: List[Tuple[np.ndarray, np.ndarray]]

        losses: List[float] = []
        history: Dict[str, List[Any]] = {"loss": losses}

        if batch_size:
            batch = list(
                zip(
                    chunk_by_size(X, batch_size),
                    chunk_by_size(y, batch_size),
                )
            )

        else:
            batch_size = X.shape[-1]
            batch = [(X, y)]

        tr = trange(epoch)
        for i in tr:

            loss: float = 0.0

            for _X, _y in batch:

                y_pred = self._forward(_X)
                loss += self._calc_loss(y_pred=y_pred, y_true=_y)
                dW, db = self._backward(y_pred=y_pred, y_true=_y)
                self._update(dW, db)

            losses.append(loss)

            tr.set_description("Epoch %i" % (i + 1))
            tr.set_postfix(loss=loss)

        self.log_run(history, epoch, batch_size)

        return history
