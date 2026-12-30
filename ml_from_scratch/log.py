import datetime, os, csv, platform, sys, subprocess
from typing import Tuple, List, Dict, Any
from pathlib import Path

RUNS_DIR = Path("runs/")
ORDER = [
    "epoch",
    "train_loss",
    "test_loss",
    "metric",
    "lr",
    "train_s",
    "test_s",
    "test_acc",
    "total_s",
    "finished_at",
]


def now(include_ms: bool = False) -> str:
    """Give formated timestamp."""
    if include_ms:
        return datetime.datetime.now().strftime("%Y-%m-%dT%H.%M.%S.%fZ")
    return datetime.datetime.now().strftime("%Y-%m-%dT%H.%M.%SZ")


def provenance() -> Dict[str, Any]:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=here,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=here,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        sha, dirty = "unknown", None
    return {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "commit": sha,
        "dirty": dirty,
    }


def _find_dir_name(name: str, suffixe: int) -> str:

    if os.path.isdir(RUNS_DIR / (name + str(suffixe))):
        return _find_dir_name(name, suffixe + 1)

    return name + str(suffixe)


def init_log(**deps) -> Path:

    timestamp = now()

    run_dir = RUNS_DIR / timestamp

    if (RUNS_DIR / timestamp).is_dir():
        run_dir = RUNS_DIR / _find_dir_name(timestamp, 1)

    run_env = run_dir / "env.txt"

    os.makedirs(run_dir)

    env = provenance()

    dirty = env["dirty"]
    state = "unknown" if dirty is None else ("dirty" if dirty else "clean")
    with open(run_env, "w") as file:
        file.write(f"Python {env['python']} | {env['os']}")
        for key, value in deps.items():
            file.write(f" | {key} {value}")
        file.write("\n")
        file.write(f"commit {env['commit']} ({state})")

    return run_dir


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
