"""Tests for config.load_config and check_config: the YAML file drives model, data and epochs."""

from pathlib import Path

import pytest
import yaml

from ml_from_scratch.config import check_config, copy_config, load_config

EXAMPLE_YAML = str(Path(__file__).resolve().parents[1] / "example.yaml")


def test_check_config_accepts_expected_structure():
    check_config(EXAMPLE_YAML)


def test_check_config_accepts_null_for_optional_path(tmp_path):
    text = Path(EXAMPLE_YAML).read_text().replace(
        "  name: xor\n", "  name: xor\n  path: null\n"
    )
    config = tmp_path / "null_path.yaml"
    config.write_text(text)

    check_config(str(config))


def test_check_config_rejects_invalid_optional_path_type(tmp_path):
    text = Path(EXAMPLE_YAML).read_text().replace(
        "  name: xor\n", "  name: xor\n  path: 42\n"
    )
    config = tmp_path / "invalid_path.yaml"
    config.write_text(text)

    with pytest.raises(ValueError, match=r"config\.data\.path must be str or None"):
        check_config(str(config))


def test_check_config_rejects_unexpected_nested_key(tmp_path):
    text = (
        Path(EXAMPLE_YAML)
        .read_text()
        .replace("input_size: 2\n", "input_size: 2\n  extra: true\n")
    )
    config = tmp_path / "extra_key.yaml"
    config.write_text(text)

    with pytest.raises(ValueError, match="unexpected keys"):
        check_config(str(config))


def test_check_config_rejects_wrong_nested_type(tmp_path):
    text = Path(EXAMPLE_YAML).read_text().replace("size: 16\n", 'size: "16"\n')
    config = tmp_path / "wrong_type.yaml"
    config.write_text(text)

    with pytest.raises(
        ValueError, match=r"config\.model\.layers\[0\]\.size must be int"
    ):
        check_config(str(config))


def test_check_config_accepts_integer_val_split(tmp_path):
    # val_split is a fraction: writing `0` instead of `0.0` should not be an error.
    text = Path(EXAMPLE_YAML).read_text().replace("val_split: 0.0", "val_split: 0")
    config = tmp_path / "int_val_split.yaml"
    config.write_text(text)

    check_config(str(config))


def test_check_config_rejects_missing_seed(tmp_path):
    text = Path(EXAMPLE_YAML).read_text().replace("seed: 42\n", "")
    config = tmp_path / "no_seed.yaml"
    config.write_text(text)

    with pytest.raises(ValueError, match=r"config is missing required keys: \['seed'\]\."):
        check_config(str(config))


def test_check_config_rejects_seed_under_model(tmp_path):
    # seed is a top-level key now: the old model.seed is an unexpected key.
    text = Path(EXAMPLE_YAML).read_text().replace(
        "input_size: 2\n", "input_size: 2\n  seed: 42\n"
    )
    config = tmp_path / "old_seed.yaml"
    config.write_text(text)

    with pytest.raises(ValueError, match=r"config\.model has unexpected keys: \['seed'\]"):
        check_config(str(config))


def test_copy_config_writes_a_config_equal_to_the_source(tmp_path):
    dst = tmp_path / "config.yaml"
    copy_config(EXAMPLE_YAML, str(dst))

    assert yaml.safe_load(dst.read_text()) == yaml.safe_load(
        Path(EXAMPLE_YAML).read_text()
    )


def test_load_config_reads_epochs_seed_model_and_data():
    data, train_ds, test_ds, epochs, seed = load_config(EXAMPLE_YAML)
    assert epochs == 500
    assert seed == 42
    assert data["model"]["layers"][0] == {"size": 16, "activation": "relu"}
    assert data["model"]["learning_rate"] == 1
    assert len(train_ds) == 1
    assert train_ds[0][0].shape == (2, 4)
    assert test_ds == []


def test_load_config_raises_when_epochs_is_missing(tmp_path):
    text = Path(EXAMPLE_YAML).read_text().replace("epochs: 500\n", "")
    config = tmp_path / "no_epochs.yaml"
    config.write_text(text)
    with pytest.raises(
        ValueError, match=r"config is missing required keys: \['epochs'\]\."
    ):
        load_config(str(config))
