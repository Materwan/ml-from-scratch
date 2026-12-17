"""End-to-end checks of the command line entry point."""

import sys
from pathlib import Path

import pytest

from ml_from_scratch.main import main
from ml_from_scratch.model import Model

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")


def test_main_writes_history_and_config_copy_to_a_run_dir(tmp_path, monkeypatch):
    cfg = tmp_path / "short.yaml"
    cfg.write_text(Path(EXAMPLE_YAML).read_text().replace("epochs: 500", "epochs: 2"))
    monkeypatch.setattr(sys, "argv", ["main", str(cfg)])

    main()

    (run_dir,) = Path("runs").iterdir()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "best.npz").exists()
    assert (run_dir / "last.npz").exists()


def test_main_rejects_more_than_one_argument(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main", "a.yaml", "b.yaml"])
    # The usage check builds a ValueError but returns it instead of raising.
    with pytest.raises(ValueError):
        main()


def test_main_leaves_no_run_dir_when_training_fails(tmp_path, monkeypatch):
    # Fail inside training, after init_log has created the run dir.
    # (An empty dataset is rejected before init_log, so it would test nothing here.)
    monkeypatch.setattr(sys, "argv", ["main", EXAMPLE_YAML])
    monkeypatch.setattr(
        Model, "_train_epoch", lambda self, ds: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    # Without runs/, init_log fails before creating the run dir and the test checks nothing.
    Path("runs").mkdir()

    with pytest.raises(RuntimeError, match="boom"):
        main()

    assert list(Path("runs").iterdir()) == []
