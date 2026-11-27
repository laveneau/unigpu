"""Tools shared by the tests."""

import pytest

import unigpu as gpu


def devices_of(backend: str):
    """Devices detected for ``backend``."""
    return [d for d in gpu.list_devices() if d.backend == backend]


requires_opencl = pytest.mark.skipif(not devices_of("opencl"), reason="OpenCL unavailable")
requires_cuda = pytest.mark.skipif(not devices_of("cuda"), reason="CUDA unavailable")
