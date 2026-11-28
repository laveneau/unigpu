"""Platform of the simulator, and the detection of its barriers (unit: the system
and the analysis of the code are mocked)."""

import pytest

from unigpu.backends.sim import analysis, provider
from unigpu.backends.sim.cooperative import CooperativeBlock, CooperativeCompiler
from unigpu.backends.sim.executor import Execution, SequentialBlock, ThreadedBlock
from unigpu.backends.sim.provider import SimDevice, SimPlatform, SimProvider
from unigpu.core.device import DeviceType
from unigpu.core.provider import PlatformProvider


def test_the_simulator_runs_its_blocks_by_the_strategy_suited_to_them(monkeypatch):
    created = {}
    monkeypatch.setattr(provider, "GridExecutor", lambda *args: created.setdefault("args", args))
    provider.grid_executor()
    compiler, strategies, detector = created["args"]
    assert isinstance(compiler, CooperativeCompiler) and detector is analysis.uses_barrier
    assert [type(strategies[e]) for e in Execution] == [SequentialBlock, CooperativeBlock,
                                                         ThreadedBlock]


def test_the_platform_has_one_simulated_device(monkeypatch):
    monkeypatch.setattr(provider.os, "cpu_count", lambda: None)
    monkeypatch.setattr(provider.os, "sysconf", {"SC_PAGE_SIZE": 4096,
                                                 "SC_PHYS_PAGES": 1 << 18}.get)
    (device,) = SimPlatform().get_devices()
    assert isinstance(device, SimDevice) and device.device_type is DeviceType.SIMULATOR
    assert (device.info.compute_units, device.info.global_memory) == (1, 1 << 30)


def test_a_device_drives_a_grid_executor(monkeypatch):
    executor = object()
    monkeypatch.setattr(provider, "grid_executor", lambda: executor)
    monkeypatch.setattr(provider, "SimDriver", lambda *args: args)
    (device,) = SimPlatform().get_devices()
    assert device.create_driver() == (device, executor)


def memory_of_the_simulator():
    (device,) = SimPlatform().get_devices()
    return device.info.global_memory


@pytest.mark.parametrize("error", [AttributeError, ValueError, OSError])
def test_the_memory_is_unknown_when_the_system_does_not_tell(monkeypatch, error):
    def sysconf(name):
        raise error(name)
    monkeypatch.setattr(provider.os, "sysconf", sysconf)
    assert memory_of_the_simulator() == 0


def test_the_memory_is_that_of_the_pages(monkeypatch):
    monkeypatch.setattr(provider.os, "sysconf", {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 2}.get)
    assert memory_of_the_simulator() == 8192


def test_the_provider_gives_the_platform_of_the_simulator():
    assert issubclass(SimProvider, PlatformProvider) and SimProvider.backend == "sim"
    assert [type(p) for p in SimProvider().get_platforms()] == [SimPlatform]


@pytest.mark.parametrize("names, expected", [({"syncthreads_or", "x"}, True), ({"x"}, False)])
def test_a_kernel_uses_a_barrier_if_it_names_one(monkeypatch, names, expected):
    monkeypatch.setattr(analysis, "names_with_callees", lambda function: names)
    assert analysis.uses_barrier(len) is expected
