"""Detection of the subgroups of an OpenCL device (unit: the warp syntaxes are mocked; the
device, which has no Python interface, is a plain object)."""

from types import SimpleNamespace

import pytest

from unigpu.backends import opencl_subgroups
from unigpu.backends.opencl_subgroups import warps_of

from ..mocks import patched


class Error(Exception):
    """``pyopencl.Error``."""


class OldDevice:
    """Device of OpenCL before 3.0, which refuses to give its features."""

    version = "OpenCL 2.1 Driver"
    extensions = "cl_khr_fp64 cl_khr_subgroups"

    @property
    def opencl_c_features(self):
        raise Error("INVALID_VALUE")


@pytest.fixture
def subgroups(monkeypatch):
    return patched(monkeypatch, opencl_subgroups, "OpenCLWarps")


@pytest.fixture
def missing(monkeypatch):
    return patched(monkeypatch, opencl_subgroups, "MissingWarps")


def device(version, extensions="", **attributes):
    return SimpleNamespace(version=version, extensions=extensions, **attributes)


def features(*names):
    return [SimpleNamespace(name=name) for name in names]


def test_the_subgroups_of_opencl_3_are_a_feature_of_the_language(subgroups):
    cl_device = device("OpenCL 3.0 Driver", "cl_khr_subgroups cl_intel_subgroups",
                       opencl_c_features=features("__opencl_c_fp64", "__opencl_c_subgroups"))
    assert warps_of(cl_device, Error) is subgroups.return_value
    subgroups.assert_called_once_with(standard="CL3.0")


@pytest.mark.parametrize("cl_device", [
    device("OpenCL 2.0 ", "cl_khr_subgroups cl_intel_subgroups"), OldDevice()])
def test_the_subgroups_of_opencl_2_are_an_extension(subgroups, cl_device):
    assert warps_of(cl_device, Error) is subgroups.return_value
    subgroups.assert_called_once_with("cl_khr_subgroups", "CL2.0")


@pytest.mark.parametrize("version", ["OpenCL 1.2 ", "OpenCL 2.0 ", "OpenCL 3.0 "])
def test_the_subgroups_of_intel_need_no_other_version(subgroups, version):
    cl_device = device(version, "cl_khr_fp64 cl_intel_subgroups", opencl_c_features=[])
    assert warps_of(cl_device, Error) is subgroups.return_value
    subgroups.assert_called_once_with("cl_intel_subgroups")


@pytest.mark.parametrize("version, extensions", [
    ("OpenCL 1.2 ", ""),                                # Apple
    ("OpenCL 3.0 PoCL", "cl_khr_fp64"),                 # POCL of the tests
    ("OpenCL 1.2 ", "cl_khr_subgroups"),                # an extension of OpenCL C 2.0
    ("OpenCL 2.0 ", "cl_intel_subgroups_short"),        # another extension
])
def test_a_device_without_subgroups_has_no_warps(missing, version, extensions):
    cl_device = device(version, extensions, opencl_c_features=features("__opencl_c_fp64"))
    assert warps_of(cl_device, Error) is missing.return_value
    missing.assert_called_once_with("this OpenCL device has no subgroups")
