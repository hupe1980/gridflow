import tomllib
from pathlib import Path

import gridflow


def test_version_is_the_crate_version() -> None:
    root = Path(__file__).resolve().parents[2] / "Cargo.toml"
    expected = tomllib.loads(root.read_text())["workspace"]["package"]["version"]
    assert gridflow.__version__ == expected
