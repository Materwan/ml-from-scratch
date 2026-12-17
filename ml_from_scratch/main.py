import numpy as np
import sys, shutil
from pathlib import Path
from .model import Model
from .config import load_config, copy_config
from .log import init_log


def main() -> None:
    if len(sys.argv) > 2:
        raise ValueError(
            f"Excpected at most one argument, got {len(sys.argv)-1}\n"
            "Usage : uv run python -m ml_from_scratch.main <config_file.yaml> | nothing."
        )

    if len(sys.argv) == 1:
        config_file = "./example.yaml"
    else:
        config_file = sys.argv[1]

    model, train_ds, test_ds, epoch = load_config(config_file)

    run_dir = init_log()
    copy_config(config_file, run_dir / "config.yaml")

    try:
        model.train(train_ds, test_ds, epoch, run_dir)
    except Exception as e:
        shutil.rmtree(run_dir)
        raise e

    print(f"Log write at {run_dir}")


if __name__ == "__main__":

    main()
