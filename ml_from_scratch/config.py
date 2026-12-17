import yaml
import numpy as np
from .model import Model
from .dataset import Dataset, load_data
from typing import Tuple, Any, Dict

STRUCTURE = {
    "epochs": int,
    "model": {
        "seed": (int, None),
        "input_size": int,
        "learning_rate": (int, float),
        "loss": str,
        "layers": [
            {
                "activation": str,
                "size": int,
            },
        ],
    },
    "data": {
        "name": str,
        "batch_size": int,
        "path": (str, None),
        "val_split": (int, float),
    },
}


def _validate_structure(data: Any, structure: Any = STRUCTURE, path: str = "config"):
    if isinstance(structure, dict):
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be a mapping.")

        optional = {
            key
            for key, child_structure in structure.items()
            if isinstance(child_structure, tuple) and None in child_structure
        }
        missing = [key for key in structure if key not in data and key not in optional]
        unexpected = [key for key in data if key not in structure]
        if missing:
            raise ValueError(f"{path} is missing required keys: {missing}.")
        if unexpected:
            raise ValueError(f"{path} has unexpected keys: {unexpected}.")

        for key, child_structure in structure.items():
            if key in data:
                _validate_structure(data[key], child_structure, f"{path}.{key}")
        return

    if isinstance(structure, list):
        if not isinstance(data, list):
            raise ValueError(f"{path} must be a list.")
        if not structure or not data:
            raise ValueError(f"{path} must contain at least one item.")
        for index, item in enumerate(data):
            _validate_structure(item, structure[0], f"{path}[{index}]")
        return

    expected_types = structure if isinstance(structure, tuple) else (structure,)
    if not any(
        data is None if expected is None else type(data) is expected
        for expected in expected_types
    ):
        expected = " or ".join(
            "None" if item is None else item.__name__ for item in expected_types
        )
        raise ValueError(f"{path} must be {expected}, got {type(data).__name__}.")


def _read_config(config_file: str) -> Any | Dict:
    with open(config_file, "r") as file:
        data = yaml.safe_load(file)
    _validate_structure(data)
    return data


def check_config(config_file: str):
    _read_config(config_file)


def load_config(config_file: str) -> Tuple[Model, Dataset, Dataset, int]:

    data = _read_config(config_file)

    epochs = data.get("epochs")
    batch_size = data.get("batch_size")

    if epochs is None:
        raise ValueError("epochs not given in the config file.")

    model = Model.from_conf(data["model"])

    train_ds, test_ds = load_data(data["data"])

    return (model, train_ds, test_ds, epochs)


def copy_config(src: str, dst: str):

    data = _read_config(src)

    with open(dst, "w") as file:
        yaml.dump(data, file)
