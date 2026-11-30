"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def run_in_tmp_dir(tmp_path, monkeypatch):
    """Model.train writes runs/<timestamp>/ relative to the cwd: keep it out of the repo."""
    monkeypatch.chdir(tmp_path)
