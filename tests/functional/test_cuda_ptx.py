"""The kernels of the project are accepted by numba-cuda's real compiler.

numba's simulator (used by default in the tests) does not check types: this
test compiles each kernel (tests, self-test, examples, benchmarks) to PTX
with the real compiler, without a GPU, in a separate process. It is skipped
if numba-cuda (or NVVM) cannot be used on the machine.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "check_cuda_ptx.py"


@pytest.fixture(scope="module")
def report():
    environment = dict(os.environ, NUMBA_ENABLE_CUDASIM="0")
    result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True,
                            timeout=600, env=environment, check=False)
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if result.returncode != 0 or not lines:
        pytest.skip(f"PTX check impossible: {result.stderr[-500:]}")
    data = json.loads(lines[-1])
    if "unavailable" in data:
        pytest.skip(f"numba-cuda unavailable: {data['unavailable']}")
    return data


def test_every_kernel_compiles_with_numba_cuda(report):
    assert report["failed"] == {}
    compiled = " ".join(report["compiled"])
    # tests, self-test, examples run as scripts, examples imported by the benchmarks
    for origin in ("functional.kernels.", "unigpu.selftest.", "__main__.", "04_reduction."):
        assert origin in compiled, origin
    assert len(report["compiled"]) > 50
