import numpy as np
import yaml
from typing import List, Tuple, Dict, Callable


def ReLu(x: np.ndarray) -> np.ndarray:
    return x * (x > 0)


def dReLu(x: np.ndarray) -> np.ndarray:
    return 1.0 * (x > 0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - x.max(axis=0))
    return e_x / e_x.sum(axis=0)


def logloss(y_pred: np.ndarray, y_true: np.ndarray):
    if y_pred.shape != y_true.shape:
        raise ValueError(
            "Shape not equal: y_pred shape must be equal to y_true shape, "
            f"but got : y_pred shape : {y_pred.shape} != y_true shape : {y_true.shape}."
        )

    eps = 1e-7
    p = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1]

    return -(1 / m) * np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


ACTIVATIONS = {"relu": ReLu, "sigmoid": sigmoid, "softmax": softmax}
ACTIVATION_DERIVATIVES = {"relu": dReLu}
LOSSES: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {"logloss": logloss}


class Model:

    def __init__(
        self,
        input_size: int,
        layers: List[Tuple[int, str]],
        loss: str,
        learning_rate: float,
    ):
        if any([type(layers[i][0]) != int for i in range(len(layers))]):
            raise ValueError("Layer sizes must be int.")
        for i in range(len(layers)):
            if ACTIVATIONS.get(layers[i][1]) is None:
                raise ValueError(
                    f"The {i}th activation does not exist : "
                    f'got "{layers[i][1]}", excpected in [{" ".join(ACTIVATIONS.keys())}]'
                )

        self.input_size = self.input_size = input_size
        self.nb_layers = len(layers)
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

        self.relu = np.vectorize(ReLu, otypes=[float])
        self.drelu = np.vectorize(dReLu, otypes=[float])
        self.sigmoid = np.vectorize(sigmoid, otypes=[float])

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
        layers = []

        for layer in model["layers"]:
            layers.append((layer["size"], layer["activation"]))

        return Model(
            input_size=input_size, layers=layers, loss=loss, learning_rate=learning_rate
        )

    def forward(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] != self.input_size:
            raise ValueError(
                f"Bad input : expected shape : ({self.input_size}, None), got {X.shape}."
            )

        self.last_in = X

        i = 1

        self.outputs[0] = np.matmul(self.weights[0], X) + self.bias[0]
        self.activations[0] = ACTIVATIONS[self.activation_fn[0]](self.outputs[0])

        while i < self.nb_layers - 1:

            self.outputs[i] = (
                np.matmul(self.weights[i], self.activations[i - 1]) + self.bias[i]
            )
            self.activations[i] = ACTIVATIONS[self.activation_fn[i]](self.outputs[i])

            i += 1

        self.outputs[i] = (
            np.matmul(self.weights[i], self.activations[i - 1]) + self.bias[i]
        )
        self.activations[i] = ACTIVATIONS[self.activation_fn[i]](self.outputs[i])

        return self.activations[i]

    def calc_loss(self, y_pred: np.ndarray, y_true: np.ndarray):
        return self.loss(y_pred, y_true)

    def backward(
        self, y_pred: np.ndarray, y_true: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        if y_pred.shape != y_true.shape:
            raise ValueError(
                "Shape not equal: y_pred shape must be equal to y_true shape, "
                f"but got : y_pred shape : {y_pred.shape} != y_true shape : {y_true.shape}."
            )

        dZ: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        dW: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers
        db: List[np.ndarray] = [np.ndarray(0)] * self.nb_layers

        i = self.nb_layers - 1

        dZ[i] = (y_pred - y_true) / y_true.shape[1]
        dW[i] = np.matmul(dZ[i], np.transpose(self.activations[i - 1]))
        db[i] = dZ[i].sum(axis=1, keepdims=True)

        i -= 1

        while i > 0:

            if ACTIVATION_DERIVATIVES.get(self.activation_fn[i]) is None:
                raise ValueError(
                    "The activation function don't have derivate or does not exist"
                    f"got {self.activation_fn[i]}, expected in"
                    f"[{" ".join(ACTIVATION_DERIVATIVES.keys())}]"
                )
            dZ[i] = np.multiply(
                np.matmul(np.transpose(self.weights[i + 1]), dZ[i + 1]),
                ACTIVATION_DERIVATIVES[self.activation_fn[i]](self.outputs[i]),
            )
            dW[i] = np.matmul(dZ[i], np.transpose(self.activations[i - 1]))
            db[i] = dZ[i].sum(axis=1, keepdims=True)

            i -= 1

        if ACTIVATION_DERIVATIVES.get(self.activation_fn[i]) is None:
            raise ValueError(
                "The activation function don't have derivate or does not exist "
                f"got {self.activation_fn[i]}, "
                f"expected in [{" ".join(ACTIVATION_DERIVATIVES.keys())}]"
            )
        dZ[i] = np.multiply(
            np.matmul(np.transpose(self.weights[i + 1]), dZ[i + 1]),
            ACTIVATION_DERIVATIVES[self.activation_fn[i]](self.outputs[i]),
        )
        dW[i] = np.matmul(dZ[i], np.transpose(self.last_in))
        db[i] = dZ[i].sum(axis=1, keepdims=True)

        return dW, db

    def update(self, dW: List[np.ndarray], db: List[np.ndarray]):

        for i in range(self.nb_layers):

            self.weights[i] = self.weights[i] - dW[i] * self.lr
            self.bias[i] = self.bias[i] - db[i] * self.lr
