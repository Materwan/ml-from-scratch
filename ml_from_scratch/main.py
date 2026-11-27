import numpy as np
from .model import Model
from .train import train

if __name__ == "__main__":

    np.random.seed(42)

    model = Model.from_yaml("./example.yaml")

    X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])
    y = np.array([[0, 1, 1, 0]])

    train(model, X, y, 500)
