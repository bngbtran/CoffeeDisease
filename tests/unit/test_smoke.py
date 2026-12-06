import importlib

import pytest


@pytest.mark.parametrize("module", ["vision", "advisory", "api", "data"])
def test_package_importable(module: str) -> None:
    assert importlib.import_module(module).__doc__
