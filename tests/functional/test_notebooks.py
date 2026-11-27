"""The notebooks are valid, stored without outputs, and the examples notebook runs.

On Colab and on iPad, they install unigpu with pip and fetch the examples
from the documentation site.

The examples notebook is executed by nbclient in quick mode (one size per
measurement), on the simulator and, when present, on OpenCL. These tests are
skipped if nbclient or ipykernel are missing (``pip install -e ".[dev]"``).
"""

from pathlib import Path

import pytest

from helpers import devices_of

nbformat = pytest.importorskip("nbformat")

NOTEBOOKS = Path(__file__).parents[2] / "notebooks"


def outputs(notebook):
    return [output for cell in notebook.cells for output in cell.get("outputs", [])]


def test_notebooks_are_valid_and_stored_without_outputs():
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    assert {p.name for p in paths} >= {"colab_gpu.ipynb", "ipad.ipynb", "examples.ipynb"}
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        assert not outputs(notebook), f"{path.name}: clear the outputs before committing"


def test_the_examples_notebook_shows_every_example():
    source = "".join(cell.source for cell in nbformat.read(NOTEBOOKS / "examples.ipynb",
                                                           as_version=4).cells)
    examples = sorted(p.stem for p in (NOTEBOOKS.parent / "examples").glob("[0-9]*.py"))
    assert all(f'example("{name}")' in source for name in examples)


@pytest.mark.parametrize("name", ["colab_gpu.ipynb", "examples.ipynb"])
def test_colab_installs_unigpu_with_pip_and_the_examples_from_the_site(name):
    """The code of the repository is private: Colab gets nothing from it."""
    source = "".join(cell.source for cell in nbformat.read(NOTEBOOKS / name, as_version=4).cells)
    assert "git clone" not in source and "TOKEN" not in source
    assert 'pip install -q "unigpu[cuda13,opencl]"' in source
    assert 'SITE = "https://unigpu.pages.xlim.fr/unigpu/"' in source
    assert 'SITE + "examples.zip"' in source


@pytest.mark.parametrize("name", ["ipad.ipynb", "examples.ipynb"])
def test_the_ipad_installs_unigpu_with_pip(name):
    source = "".join(cell.source for cell in nbformat.read(NOTEBOOKS / name, as_version=4).cells)
    assert '%pip install "unigpu[metal-rubicon]"' in source
    assert "repository folder" not in source


@pytest.mark.parametrize("device", ["sim"] + (["opencl"] if devices_of("opencl") else []))
def test_the_examples_notebook_runs(monkeypatch, device):
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    monkeypatch.setenv("UNIGPU_DEVICE", device)
    monkeypatch.setenv("UNIGPU_NOTEBOOK_QUICK", "1")
    monkeypatch.delenv("NUMBA_ENABLE_CUDASIM", raising=False)   # faster without it
    notebook = nbformat.read(NOTEBOOKS / "examples.ipynb", as_version=4)
    nbclient.NotebookClient(notebook, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
    text = "".join(output.get("text", "") for output in outputs(notebook))
    images = sum("image/png" in output.get("data", {}) for output in outputs(notebook))
    assert "WRONG" not in text and text.count("correct") >= 12
    assert images >= 12 or "install matplotlib" in text
