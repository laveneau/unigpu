"""The installation options of pyproject.toml."""

from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11+

ROOT = Path(__file__).resolve().parents[2]


def options():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)["project"]["optional-dependencies"]


@pytest.mark.parametrize(("option", "toolkit"), [("cuda", "cu12"), ("cuda13", "cu13")])
def test_each_cuda_option_installs_numba_cuda_for_its_toolkit(option, toolkit):
    """CUDA 12 for the older drivers, CUDA 13 where it is already there (Colab)."""
    assert options()[option] == [f"numba-cuda[{toolkit}]", "numpy<2.5"]
