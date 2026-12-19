import argparse
from pathlib import Path
import numpy as np
from ml_from_scratch.config import load_config
from ml_from_scratch.model import Model
from .torch_ref import TorchModel, ds_to_tensor, copy_weights_from


def compare(config: str) -> None:
    data, train_ds, _test_ds, epochs, seed = load_config(config)

    scratch = Model.from_conf(data["model"], rng=np.random.default_rng(seed))
    torch_model = TorchModel.from_conf(data["model"])
    copy_weights_from(scratch, torch_model)
    torch_ds = ds_to_tensor(train_ds)

    print(f"{'epoch':>5}  {'scratch':>12}  {'torch':>12}  {'|diff|':>10}")
    worst = 0.0
    for epoch in range(1, epochs + 1):
        a = scratch._train_epoch(train_ds)
        b = torch_model._train_epoch(torch_ds)
        worst = max(worst, abs(a - b))
        print(f"{epoch:>5}  {a:>12.8f}  {b:>12.8f}  {abs(a - b):>10.2e}")

    print(f"max |diff| over {epochs} epochs: {worst:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="benchmarks.run")
    parser.add_argument("--config", type=Path, default="./example.yaml")

    args = parser.parse_args()
    compare(args.config)


if __name__ == "__main__":

    main()
