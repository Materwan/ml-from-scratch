import datetime, os, csv
from typing import Tuple, List, Dict, Any

RUNS_DIR = "runs/"
ORDER = [
    "epoch",
    "train_loss",
    "test_loss",
    "metric",
    "lr",
    "train_s",
    "test_s",
    "total_s",
    "finished_at",
]


def now(include_ms: bool = False) -> str:
    """Give formated timestamp."""
    if include_ms:
        return datetime.datetime.now().strftime("%Y-%m-%dT%H.%M.%S.%fZ")
    return datetime.datetime.now().strftime("%Y-%m-%dT%H.%M.%SZ")


def _find_dir_name(name: str, suffixe: int) -> str:

    if os.path.isdir(name + str(suffixe)):
        return _find_dir_name(name, suffixe + 1)

    return name + str(suffixe)


def init_log() -> Tuple[str, str, str]:

    timestamp = now()

    run_dir = os.path.join(RUNS_DIR, timestamp)

    if os.path.isdir(run_dir):
        run_dir = _find_dir_name(run_dir, 1)

    run_history = os.path.join(run_dir, "history.csv")
    run_config = os.path.join(run_dir, "config.yaml")

    os.makedirs(run_dir)

    return run_dir, run_history, run_config


def write_head(writer: csv.DictWriter, headers: List[str]):

    res = []

    for item in ORDER:
        if item in headers:
            res.append(item)

    writer.writerow(res)


def write_line(writer: csv.DictWriter, metrics: Dict[str, Any]):

    res = []

    for item in ORDER:
        if item in metrics:
            res.append(str(metrics[item]))

    writer.writerow(res)
