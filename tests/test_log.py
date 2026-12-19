"""Tests for run logging helpers: timestamps, run directories and CSV rows."""

import csv
import io
import re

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
    run_dir = log.init_log()

    assert run_dir.is_dir()
    assert run_dir.parent == log.RUNS_DIR


def test_init_log_writes_env_txt():
    run_dir = log.init_log()

    lines = (run_dir / "env.txt").read_text().splitlines()
    assert lines[0].startswith("Python ")
    assert lines[1].startswith("commit ")


def test_init_log_writes_extra_deps_on_the_first_env_line():
    run_dir = log.init_log(numpy="1.26.4")

    first = (run_dir / "env.txt").read_text().splitlines()[0]
    assert first.endswith(" | numpy 1.26.4")

    plain = log.init_log()
    assert "numpy" not in (plain / "env.txt").read_text().splitlines()[0]


def test_init_log_twice_in_the_same_second_uses_two_dirs(monkeypatch):
    # The run dir name only has second resolution: a second run in the same
    # second must get its own directory.
    monkeypatch.setattr(log, "now", lambda include_ms=False: "fixed")
    first = log.init_log()
    second = log.init_log()

    assert first != second
    assert first.is_dir() and second.is_dir()


def test_provenance_is_unknown_when_git_fails(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(log.subprocess, "check_output", no_git)
    env = log.provenance()

    assert env["commit"] == "unknown"
    assert env["dirty"] is None


def test_init_log_writes_unknown_state_when_git_fails(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(log.subprocess, "check_output", no_git)
    run_dir = log.init_log()

    assert (run_dir / "env.txt").read_text().splitlines()[1] == "commit unknown (unknown)"


def test_provenance_is_dirty_when_status_lists_changes(monkeypatch):
    def fake_git(cmd, **kwargs):
        if cmd[1] == "rev-parse":
            return "abc1234\n"
        return " M ml_from_scratch/model.py\n"

    monkeypatch.setattr(log.subprocess, "check_output", fake_git)
    env = log.provenance()

    assert env["commit"] == "abc1234"
    assert env["dirty"] is True


def test_write_head_keeps_the_log_order():
    buf, writer = _writer()
    log.write_head(writer, ["test_loss", "epoch", "train_loss"])
    assert buf.getvalue() == "epoch,train_loss,test_loss\n"


def test_write_line_writes_values_in_the_log_order():
    buf, writer = _writer()
    log.write_line(writer, {"lr": 0.5, "epoch": 3, "train_loss": 0.25})
    assert buf.getvalue() == "3,0.25,0.5\n"
