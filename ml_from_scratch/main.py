import sys
from .model import run_scratch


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

    run_scratch(config_file)


if __name__ == "__main__":

    main()
