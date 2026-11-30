import yaml
import numpy as np
from .model import Model
from typing import Tuple


def load_config(config_file: str) -> Tuple[Model, int, int]:

    with open(config_file, "r") as file:
        data = yaml.load(file, Loader=yaml.FullLoader)

    epoch = data.get("epoch")
    batch_size = data.get("batch_size")
    seed = data.get("seed", 42)
    np.random.seed(seed)

    if epoch is None:
        raise ValueError("Epoch not given in the config file.")

    model = Model.from_yaml(config_file)

    return (model, epoch, batch_size)
