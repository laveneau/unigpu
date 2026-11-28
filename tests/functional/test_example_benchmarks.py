"""The benchmarks of the examples give correct results, on each device."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from unigpu import benchmark

EXAMPLES = Path(__file__).parents[2] / "examples"
sys.path.insert(0, str(EXAMPLES))

import benchmarks  # noqa: E402  (in examples/, added to the import path above)


@pytest.mark.parametrize("case", benchmarks.ALL, ids=lambda case: case.name.split(" (")[0])
def test_each_benchmark_is_correct_on_each_device(device, case):
    # the smallest simulator size: fast everywhere (numba's simulator included)
    (result,) = benchmark.run(case, plan=benchmark.Plan(sizes=case.simulator_sizes[:1], repeats=1))
    assert result.correct, benchmark.format_table([result])
    assert result.kernel_ms > 0 and result.numpy_ms >= 0


def test_sizes_go_from_too_small_to_large_enough():
    for case in benchmarks.ALL:
        assert list(case.sizes) == sorted(case.sizes) and len(case.sizes) >= 5, case.name
        # the simulator is very slow: a few thousand elements or cells at most
        largest = max(case.simulator_sizes)
        assert (largest ** 2 if case.size_label is benchmarks.square else largest) <= 4096, \
            case.name


def test_the_smoothing_sizes_fill_whole_blocks():
    # the kernel of example 10 assumes complete blocks
    assert all(n % benchmarks.THREADS == 0 for n in (*benchmarks.SMOOTHING.sizes,
                                                      *benchmarks.SMOOTHING.simulator_sizes))


def test_mandelbrot_numpy_matches_the_definition():
    image = benchmarks.mandelbrot_numpy(np.zeros((3, 4), np.int32))
    assert image.shape == (3, 4) and image.max() == benchmarks.MAX_ITER   # (0, 0) never escapes
    assert image[0, 0] < 3                                   # corner (-2, -1.5): escapes quickly


def test_command_line_runs_every_benchmark_quickly():
    result = subprocess.run([sys.executable, "benchmarks.py", "sim", "--quick"], cwd=EXAMPLES,
                            capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("— CPU simulator") == len(benchmarks.ALL)
    assert "WRONG" not in result.stdout
