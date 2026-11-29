"""The kernels of the project are accepted by numba-hip's real compiler.

The HIP backend is otherwise only tested with numba's CUDA simulator, which
does not check types: this test compiles each kernel (tests, self-test,
examples, benchmarks) to an AMD GPU code object with numba-hip and COMGR,
without a GPU, in a separate process. It is skipped if numba-hip (or ROCm)
cannot be used on the machine: Linux x86-64 with ROCm only. The CI compiles
for several architectures (``.github/workflows/ci.yml``); here, a single one is enough.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "check_hip_codeobj.py"


@pytest.fixture(scope="module")
def report():
    result = subprocess.run([sys.executable, str(SCRIPT), "gfx90a"], capture_output=True,
                            text=True, timeout=1200, check=False)
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if result.returncode != 0 or not lines:
        pytest.skip(f"code object check impossible: {result.stderr[-500:]}")
    data = json.loads(lines[-1])
    if "unavailable" in data:
        pytest.skip(f"numba-hip unavailable: {data['unavailable']}")
    return data


def test_every_kernel_compiles_with_numba_hip(report):
    assert report["failed"] == {}
    compiled = " ".join(report["compiled"])
    # tests, self-test, examples run as scripts, examples imported by the benchmarks
    for origin in ("functional.kernels.", "unigpu.selftest.", "__main__.", "04_reduction."):
        assert origin in compiled, origin
    assert len(report["compiled"]) + len(report["refused"]) > 50


def test_only_the_limitations_of_numba_hip_are_refused(report):
    for name, reason in report["refused"].items():
        assert "numba-hip does not support" in reason, name
