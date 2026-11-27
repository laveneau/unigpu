"""print() in kernels (simulator and OpenCL)."""

import numpy as np
import pytest

import unigpu as gpu

from helpers import devices_of, requires_opencl
from . import kernels as K

pytestmark = pytest.mark.filterwarnings("ignore::unigpu.UnigpuPerformanceWarning")


def test_print_in_simulator(sim_device, capsys):
    K.print_values[1, 2](np.array([1.5, 2.5], np.float32))
    output = capsys.readouterr().out
    assert "thread 0 value 1.5" in output and "thread 1 value 2.5" in output


@requires_opencl
def test_print_in_opencl(capfd):
    with gpu.device_scope(devices_of("opencl")[0]):
        K.print_values[1, 2](np.array([1.5, 2.5], np.float32))
        gpu.synchronize()
    output = capfd.readouterr().out
    assert "thread 0 value 1.500000" in output and "thread 1 value 2.500000" in output
