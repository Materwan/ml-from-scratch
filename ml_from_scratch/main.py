import numpy as np
import sys
from .model import Model
from .config import load_config


def main() -> None:
    if len(sys.argv) > 2:
        return ValueError(
            f"Excpected at most one argument, got {len(sys.argv)-1}\n"
            "Usage : uv run python -m ml_from_scratch.main <config_file.yaml> | nothing."
        )

    if len(sys.argv) == 1:
        config_file = "./example.yaml"
    else:
        config_file = sys.argv[1]

    model, epoch, batch_size = load_config(config_file)

    X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])
    y = np.array([[0, 1, 1, 0]])

    _ = model.train(X, y, epoch, batch_size)


if __name__ == "__main__":

    main()
