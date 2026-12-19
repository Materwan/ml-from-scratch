import argparse
from pathlib import Path
from ml_from_scratch.main import run_scratch
from .torch_ref import run_torch


def main() -> None:
    parser = argparse.ArgumentParser(prog="run")
    parser.add_argument("--config", type=Path, default="./example.yaml")

    parse = parser.parse_args()

    run_scratch(parse.config)
    run_torch(parse.config)


if __name__ == "__main__":

    main()
