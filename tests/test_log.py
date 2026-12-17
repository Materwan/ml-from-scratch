"""Tests for run logging helpers: timestamps, run directories and CSV rows."""

import csv
import io
import os
import re
from pathlib import Path

from ml_from_scratch import log


def _writer():
    buf = io.StringIO()
    return buf, csv.writer(buf, lineterminator="\n")


def test_now_has_second_resolution():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}\.\d{2}\.\d{2}Z", log.now())


def test_now_with_ms_has_microseconds():
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}\.\d{2}\.\d{2}\.\d{6}Z", log.now(True)
    )


def test_init_log_creates_run_dir_under_runs():
    run_dir, history, config = log.init_log()

    assert Path(run_dir).is_dir()
    assert Path(run_dir).parent == Path(log.RUNS_DIR)
    assert history == os.path.join(run_dir, "history.csv")
    assert config == os.path.join(run_dir, "config.yaml")


def test_init_log_twice_in_the_same_second_does_not_crash(monkeypatch):
    # The run dir name only has second resolution: two runs started in the same
    # second collide on os.mkdir.
    monkeypatch.setattr(log, "now", lambda include_ms=False: "fixed")
    log.init_log()
    log.init_log()


def test_write_head_keeps_the_log_order():
    buf, writer = _writer()
    log.write_head(writer, ["test_loss", "epoch", "train_loss"])
    assert buf.getvalue() == "epoch,train_loss,test_loss\n"


def test_write_line_writes_values_in_the_log_order():
    buf, writer = _writer()
    log.write_line(writer, {"lr": 0.5, "epoch": 3, "train_loss": 0.25})
    assert buf.getvalue() == "3,0.25,0.5\n"
