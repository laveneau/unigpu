"""Tools shared by the examples: import path, choice of the device, problem sizes.

Each example takes the device to use as an argument:

    python 01_vector_addition.py            # best available device
    python 01_vector_addition.py sim        # simulator (basic version, no GPU)
    python 01_vector_addition.py opencl     # first OpenCL device
    python 01_vector_addition.py opencl:0:1 # platform 0, device 1
    python 01_vector_addition.py cuda       # NVIDIA GPU

Importing this module also makes ``unigpu`` importable from a copy of the
repository, without installing it: if needed, the root of the repository is
added to the import path. This is why each example imports
``common`` before ``unigpu``.
"""

import importlib.util
import sys
from pathlib import Path


def _make_unigpu_importable():
    """Add the root of the repository to the import path if ``unigpu`` is not installed."""
    if importlib.util.find_spec("unigpu") is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


_make_unigpu_importable()

import unigpu as gpu  # noqa: E402  (after the possible addition to the import path)


def requested_device():
    """Look for the device in the command-line arguments.

    :return: the first argument that is not an option (or None).
    """
    return next((argument for argument in sys.argv[1:] if not argument.startswith("-")), None)


def choose_device():
    """Select the device given as an argument (if any) and print it.

    :return: the current device.
    """
    requested = requested_device()
    if requested is not None:
        gpu.select_device(requested)
    device = gpu.get_current_device()
    print(f"Device: {device.name} [{device.key}]")
    return device


def size(normal, simulated):
    """Choose the size of a problem: smaller on the simulator, which is very slow.

    :param normal: size for the other devices.
    :param simulated: size for the simulator.
    :return: one or the other, depending on the current device.
    """
    on_simulator = gpu.get_current_device().device_type == gpu.DeviceType.SIMULATOR
    return simulated if on_simulator else normal
