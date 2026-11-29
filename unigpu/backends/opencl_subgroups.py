"""Subgroups of an OpenCL device: they are its warps.

The version of OpenCL is not enough: POCL announces OpenCL 3.0 without subgroups, and
Intel gives some in OpenCL 1.2. ``opencl_c_version`` is not used: OpenCL 3.0 devices may
give an older version there.
"""

from __future__ import annotations

from typing import Any, Type

from ..compiler.dialects.opencl import OpenCLWarps
from ..compiler.dialects.warps import MissingWarps, WarpSyntax

#: Feature of OpenCL C 3.0, and the extensions of the other versions.
FEATURE = "__opencl_c_subgroups"
KHRONOS_EXTENSION = "cl_khr_subgroups"
INTEL_EXTENSION = "cl_intel_subgroups"


def warps_of(cl_device: Any, error: Type[Exception]) -> WarpSyntax:
    """Warps of a ``pyopencl.Device``.

    :param error: ``pyopencl.Error``, raised by a device that cannot give an information.
    """
    extensions = cl_device.extensions.split()
    if _has_feature(cl_device, error):
        return OpenCLWarps(standard="CL3.0")
    if KHRONOS_EXTENSION in extensions and cl_device.version.startswith("OpenCL 2."):
        return OpenCLWarps(KHRONOS_EXTENSION, "CL2.0")
    if INTEL_EXTENSION in extensions:
        return OpenCLWarps(INTEL_EXTENSION)
    return MissingWarps("this OpenCL device has no subgroups")


def _has_feature(cl_device: Any, error: Type[Exception]) -> bool:
    """Does the OpenCL C 3.0 compiler of the device have subgroups?"""
    try:
        features = cl_device.opencl_c_features
    except (AttributeError, error):  # before OpenCL 3.0, or PyOpenCL built without it
        return False
    return any(feature.name == FEATURE for feature in features)
