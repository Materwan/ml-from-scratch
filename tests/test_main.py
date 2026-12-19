"""End-to-end checks of the command line entry point."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch.main import main
from ml_from_scratch.model import Model, load_checkpoint, run_scratch

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")


def _short_config(tmp_path, name="short.yaml", **replacements) -> str:
    text = Path(EXAMPLE_YAML).read_text().replace("epochs: 500", "epochs: 3")
    for old, new in replacements.items():
        text = text.replace(old, new)
    cfg = tmp_path / name
    cfg.write_text(text)
    return str(cfg)


def test_run_scratch_gives_the_same_weights_for_the_same_seed(tmp_path):
    run_scratch(_short_config(tmp_path))
    run_scratch(_short_config(tmp_path))

    first, second = sorted(Path("runs").iterdir())
    m1, _, _ = load_checkpoint(first, "last.npz")
    m2, _, _ = load_checkpoint(second, "last.npz")
    for W1, W2 in zip(m1.weights, m2.weights):
        np.testing.assert_array_equal(W1, W2)


def test_run_scratch_seed_changes_the_initial_weights(tmp_path):
    run_scratch(_short_config(tmp_path))
    run_scratch(_short_config(tmp_path, name="other.yaml", **{"seed: 42": "seed: 7"}))

    first, second = sorted(Path("runs").iterdir())
    m1, _, _ = load_checkpoint(first, "last.npz")
    m2, _, _ = load_checkpoint(second, "last.npz")
    assert not np.array_equal(m1.weights[0], m2.weights[0])


def test_run_scratch_records_numpy_version_in_env(tmp_path):
    run_scratch(_short_config(tmp_path))

    (run_dir,) = Path("runs").iterdir()
    first_line = (run_dir / "env.txt").read_text().splitlines()[0]
    assert first_line.endswith(f" | numpy {np.__version__}")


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
