import argparse
from pathlib import Path
from ml_from_scratch.main import run_scratch
from .torch_ref import run_torch


def run_numpy(config: str):

    run_scratch(config)


def main() -> None:
    parser = argparse.ArgumentParser(prog="run")
    parser.add_argument("--config", type=Path, default="./example.yaml")
    parser.add_argument("--backend", required=True, choices=["scratch", "torch"])

    parse = parser.parse_args()

    if parse.backend == "scratch":
        run_scratch(parse.config)
    elif parse.backend == "torch":
        run_torch(parse.config)


if __name__ == "__main__":

    main()
