"""Common configuration of the tests.

By default, the CUDA backend is tested with numba's simulator
(``NUMBA_ENABLE_CUDASIM=1``), which needs no NVIDIA GPU, but numba-hip refuses
to start with it. On a machine with an NVIDIA or AMD GPU,
``UNIGPU_TEST_CUDA=real pytest`` tests the real GPU.
"""

import os
import sys
from pathlib import Path

if os.environ.get("UNIGPU_TEST_CUDA") != "real":
    os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")

sys.path.insert(0, str(Path(__file__).parent))

import pytest

import unigpu as gpu
from unigpu.core import session as session_module

DEVICES = gpu.list_devices()


def _device_id(device):
    return device.key


@pytest.fixture(params=DEVICES, ids=_device_id)
def device(request):
    """Run the test on each detected device (simulator, OpenCL, CUDA...)."""
    session = session_module.get_session()
    session.select_device(request.param)
    yield request.param
    session.select_device(DEVICES[0])


@pytest.fixture
def sim_device():
    """The simulator as the current device."""
    session = session_module.get_session()
    device = session.select_device("sim")
    yield device
    session.select_device(DEVICES[0])


@pytest.fixture
def isolated_session():
    """Replace the global session for the duration of a test (fake providers)."""
    previous = session_module.set_session(None)
    yield session_module
    session_module.set_session(previous)

