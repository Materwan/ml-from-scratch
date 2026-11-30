"""Tests for config.load_config: epoch and batch_size come from the YAML file."""

from pathlib import Path

import pytest

from ml_from_scratch.config import load_config

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")


def test_load_config_reads_model_epoch_and_batch_size():
    model, epoch, batch_size = load_config(EXAMPLE_YAML)
    assert (epoch, batch_size) == (500, 3)
    assert model.nb_layers == 2
    assert model.lr == 1


def test_load_config_raises_when_epoch_is_missing(tmp_path):
    text = Path(EXAMPLE_YAML).read_text().replace("epoch: 500\n", "")
    config = tmp_path / "no_epoch.yaml"
    config.write_text(text)
    with pytest.raises(ValueError, match="Epoch"):
        load_config(str(config))
