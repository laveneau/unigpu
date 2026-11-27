"""The examples of the course run without errors (on the simulator: basic version)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).parents[2] / "examples").glob("[0-9]*.py"))


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.stem)
def test_example_runs_on_the_simulator(example):
    environment = dict(os.environ, PYTHONPATH=str(example.parents[1]))
    result = subprocess.run([sys.executable, example.name, "sim"], cwd=example.parent,
                            capture_output=True, text=True, timeout=300, env=environment,
                            check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("example", EXAMPLES[:2], ids=lambda path: path.stem)
def test_example_runs_without_installing_unigpu(example):
    """As on an iPad (Pythonista, Code App): run from the root, without PYTHONPATH."""
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    root = example.parents[1]
    result = subprocess.run([sys.executable, str(example.relative_to(root)), "sim"], cwd=root,
                            capture_output=True, text=True, timeout=300, env=environment,
                            check=False)
    assert result.returncode == 0, result.stderr


def test_examples_are_found():
    assert len(EXAMPLES) >= 10
