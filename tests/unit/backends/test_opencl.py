"""OpenCL backend: discovery (with a fake PyOpenCL) and real driver (POCL)."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends import opencl as ocl
from unigpu.backends.translation import translation_in
from unigpu.compiler import types as T
from unigpu.core.device import DeviceType
from unigpu.core.launch import LaunchParameters
from unigpu.core.provider import BackendUnavailableError
from unigpu.errors import CompilationError, LaunchError, UnigpuError

from helpers import devices_of, requires_opencl


class FakeError(Exception):
    pass


def fake_cl(platforms=None, error=None):
    def get_platforms():
        if error:
            raise FakeError(error)
        return platforms or []

    device_type = SimpleNamespace(GPU=4, CPU=2, ACCELERATOR=8)
    return SimpleNamespace(get_platforms=get_platforms, Error=FakeError,
                           device_type=device_type)


def fake_device(type_flags, extensions="cl_khr_fp64"):
    return SimpleNamespace(name=" Fake GPU ", vendor=" Vendor ", type=type_flags,
                           max_compute_units=8, max_work_group_size=256,
                           max_work_item_sizes=[256, 256], local_mem_size=32768,
                           global_mem_size=1 << 30, max_mem_alloc_size=1 << 28,
                           extensions=extensions,
                           version="OpenCL 1.2 ", driver_version=" 1.0")


def test_provider_reports_missing_pyopencl():
    def loader():
        raise BackendUnavailableError("PyOpenCL is not installed")

    provider = ocl.OpenCLProvider(loader)
    assert provider.get_platforms() == [] and "PyOpenCL" in provider.unavailable_reason


def test_provider_reports_missing_icd():
    provider = ocl.OpenCLProvider(lambda: fake_cl(error="PLATFORM_NOT_FOUND_KHR"))
    assert provider.get_platforms() == []
    assert "no OpenCL driver" in provider.unavailable_reason


def test_discovery_with_a_fake_pyopencl():
    platform = SimpleNamespace(name="Fake CL ", vendor="Vendor ", version="OpenCL 3.0 ",
                               get_devices=lambda: [fake_device(4), fake_device(2, ""),
                                                    fake_device(1)])
    provider = ocl.OpenCLProvider(lambda: fake_cl([platform]))
    (found,) = provider.get_platforms()
    assert (found.name, found.vendor, found.version) == ("Fake CL", "Vendor", "OpenCL 3.0")
    gpu_device, cpu_device, other = found.get_devices()
    info = gpu_device.info
    assert info.device_type is DeviceType.GPU and info.name == "Fake GPU"
    assert info.max_block_dims == (256, 256, 1) and info.supports_float64
    assert cpu_device.device_type is DeviceType.CPU and not cpu_device.info.supports_float64
    assert other.device_type is DeviceType.ACCELERATOR
    assert "OpenCL 1.2 — driver 1.0" == info.driver_version


def test_the_dialect_follows_the_support_of_float64():
    platform = SimpleNamespace(name="Fake CL", vendor="Vendor", version="OpenCL 3.0",
                               get_devices=lambda: [fake_device(4), fake_device(2, "")])
    (found,) = ocl.OpenCLProvider(lambda: fake_cl([platform])).get_platforms()
    with_fp64, without = (device.dialect() for device in found.get_devices())
    assert with_fp64.default_float == T.FLOAT64 and with_fp64.supports_float64
    assert without.default_float == T.FLOAT32 and not without.supports_float64


def test_real_import():
    pytest.importorskip("pyopencl")
    assert ocl.import_pyopencl().__name__ == "pyopencl"


@gpu.jit
def dynamic_ones(out):
    buffer = gpu.shared.array(0, gpu.float32)
    buffer[gpu.threadIdx.x] = 1.0
    gpu.syncthreads()
    out[gpu.threadIdx.x] = buffer[gpu.threadIdx.x]


class MarkersWithoutTimestamps:
    """PyOpenCL whose markers have no usable timestamp (Mesa's RustiCL gives zeros).

    :param profile: profiling information of the markers (``None``: unavailable).
    """

    def __init__(self, cl, profile):
        self._cl, self._profile = cl, profile
        self.markers = 0

    def __getattr__(self, name):
        return getattr(self._cl, name)

    def enqueue_marker(self, queue):
        self.markers += 1
        marker = self._cl.enqueue_marker(queue)
        return SimpleNamespace(wait=marker.wait, profile=self._profile_of())

    def _profile_of(self):
        if self._profile is not None:
            return self._profile
        error = self._cl.Error

        class Unavailable:
            @property
            def end(self):
                raise error("PROFILING_INFO_NOT_AVAILABLE")

        return Unavailable()


@requires_opencl
class TestPoclDriver:
    @pytest.fixture
    def driver(self):
        return devices_of("opencl")[0].create_driver()

    def test_compilation_errors_show_the_source(self, driver):
        from unigpu.compiler.interface import ProgramSource
        from unigpu.core.options import JitSettings
        bad = ProgramSource("__kernel void k() { syntax error }", "k", (), ())
        with pytest.raises(CompilationError, match=r"1 \| __kernel void k\(\)"):
            driver._build(bad, JitSettings())

    def test_fastmath_build_option(self, driver, monkeypatch):
        captured = {}
        original = driver.cl.Program

        class SpyProgram:
            def __init__(self, context, source):
                self._program = original(context, source)

            def build(self, options):
                captured["options"] = options
                return self._program.build(options=options)

        monkeypatch.setattr(driver.cl, "Program", SpyProgram)

        @gpu.jit(fastmath=True)
        def k(a):
            a[0] = 1

        driver.launch(k, LaunchParameters.create((1, 1)), [driver.device_array(1, np.float32)])
        assert captured["options"] == [ocl.FAST_MATH_OPTION]

    def test_kernel_specific_limits(self, driver):
        with pytest.raises(LaunchError, match="at most 8 threads"):
            driver._check_kernel_limits(ocl.MeasuredKernel(None, 8, 0),
                                        LaunchParameters.create((1, 16)))
        static = driver.device.info.shared_memory_per_block
        with pytest.raises(LaunchError, match="not enough shared memory"):
            driver._check_kernel_limits(ocl.MeasuredKernel(None, 64, static),
                                        LaunchParameters.create((1, 16), sharedmem=4))

    def test_dynamic_shared_memory_of_a_launch_is_not_counted_twice(self, driver, monkeypatch):
        # As the specification asks (and unlike POCL), CL_KERNEL_LOCAL_MEM_SIZE counts the
        # local memory of the arguments already set: that of the previous launch.
        cl = driver.cl

        class SpecificationKernel(cl.Kernel):
            local = 0

            def set_args(self, *args):
                self.local = sum(a.size for a in args if isinstance(a, cl.LocalMemory))
                return super().set_args(*args)

            def get_work_group_info(self, what, device):
                value = super().get_work_group_info(what, device)
                if what == cl.kernel_work_group_info.LOCAL_MEM_SIZE:
                    value += self.local
                return value

        monkeypatch.setattr(cl, "Kernel", SpecificationKernel)
        nbytes = int(driver.device.info.shared_memory_per_block * 0.6) // 4 * 4
        out = driver.device_array(4, np.float32)
        for _ in range(3):  # 60 % of the local memory, at each launch
            driver.launch(dynamic_ones, LaunchParameters.create((1, 4), sharedmem=nbytes), [out])
        np.testing.assert_array_equal(out.copy_to_host(), np.ones(4))

    @pytest.mark.parametrize("marker", [SimpleNamespace(end=0), None],
                             ids=["zero timestamps", "no profiling information"])
    def test_events_without_timestamped_markers_use_an_empty_kernel(self, marker):
        device = devices_of("opencl")[0]
        cl = MarkersWithoutTimestamps(device.platform.cl, marker)
        driver = ocl.OpenCLDriver(device, cl, translation_in(device.dialect()))
        start, end = driver.create_event(), driver.create_event()
        start.record()
        driver.launch(dynamic_ones, LaunchParameters.create((1, 4), sharedmem=16),
                      [driver.device_array(4, np.float32)])
        end.record()
        end.synchronize()
        assert cl.markers == 1  # only the detection, at the creation of the driver
        assert end.query() and start.elapsed_time(end) > 0

    def test_buffers_larger_than_the_driver_allows_are_refused(self, driver, monkeypatch):
        import dataclasses

        from unigpu.errors import DeviceMemoryError

        info = driver.device.info
        assert info.max_allocation == driver.cl_device.max_mem_alloc_size > 0
        monkeypatch.setattr(driver.device, "info", dataclasses.replace(info, max_allocation=1024))
        driver.device_array(256, np.float32)  # 1 KiB: allowed
        with pytest.raises(DeviceMemoryError, match=r"2\.0 KiB .* at most 1\.0 KiB per array"):
            driver.device_array(512, np.float32)

    def test_events_use_driver_timestamps(self, driver):
        start, end = driver.create_event(), driver.create_event()
        assert not start.query()
        start.synchronize()
        start.wait()
        stream = driver.create_stream()
        start.record(stream)
        end.record(stream)
        end.wait(stream)
        end.synchronize()
        assert end.query() and start.elapsed_time(end) >= 0


class TestOpenCLEvent:
    """Unit: the driver is mocked."""

    def test_an_event_not_recorded_has_no_timestamp(self):
        event = ocl.OpenCLEvent(mock.create_autospec(ocl.OpenCLDriver, instance=True))
        with pytest.raises(UnigpuError, match="not recorded"):
            event.timestamp_ns()

    def test_the_timestamp_is_the_end_of_the_marker(self):
        driver = mock.create_autospec(ocl.OpenCLDriver, instance=True)
        driver.enqueue_timestamp.return_value = SimpleNamespace(profile=SimpleNamespace(end=42))
        event = ocl.OpenCLEvent(driver)
        event._record(SimpleNamespace(queue="queue"))
        driver.enqueue_timestamp.assert_called_once_with("queue")
        assert event.timestamp_ns() == 42
