"""A smoke-test run must not overwrite the model committed under models/vision/."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
from vision.train import SMOKE_DIR, output_dir  # noqa: E402

CFG = {"serving": {"model_dir": "models/vision"}}


def test_full_run_writes_serving_dir():
    assert output_dir(CFG, None, None) == Path("models/vision")


def test_smoke_run_writes_elsewhere():
    assert output_dir(CFG, None, 64) == SMOKE_DIR != Path("models/vision")


def test_explicit_out_dir_wins():
    assert output_dir(CFG, Path("x"), 64) == Path("x")
    assert output_dir(CFG, Path("x"), None) == Path("x")
