"""Platform of the simulator (unit: the system, the strategies, the compiler of the barriers,
the planner, the executor, the driver, the specifications, the devices and the platforms are
mocked)."""

import pytest

from unigpu.backends.sim import provider
from unigpu.backends.sim.checked import MemoryState
from unigpu.backends.sim.cooperative import CooperativeCompiler
from unigpu.backends.sim.planner import Execution
from unigpu.backends.sim.provider import SimDevice, SimPlatform, SimProvider
from unigpu.core.device import DeviceInfo, DeviceType
from unigpu.core.provider import PlatformProvider

from ..mocks import mock_of, patched

PARTS = ("CooperativeCompiler", "SequentialBlock", "CooperativeBlock", "ThreadedBlock",
         "ExecutionPlanner")


def test_the_simulator_runs_its_blocks_by_the_strategy_suited_to_them(monkeypatch):
    parts = {name: patched(monkeypatch, provider, name) for name in PARTS}
    compilers = [mock_of(CooperativeCompiler), mock_of(CooperativeCompiler)]
    parts["CooperativeCompiler"].side_effect = compilers
    assert provider.execution_planner() is parts["ExecutionPlanner"].return_value
    strategies = {Execution.SEQUENTIAL: parts["SequentialBlock"].return_value,
                  Execution.COOPERATIVE: parts["CooperativeBlock"].return_value,
                  Execution.THREADED: parts["ThreadedBlock"].return_value}
    parts["ExecutionPlanner"].assert_called_once_with(
        compilers, strategies, provider.uses_barrier)
    assert parts["CooperativeCompiler"].call_args_list == [
        ((provider.LoopRewriter,),), ((provider.KeptLoops,),)]
    parts["CooperativeBlock"].assert_called_once_with(
        provider.GeneratorThread, provider.thread_progress, provider.RepeatedState)


def test_the_progress_of_a_thread_watches_its_states_at_a_growing_pace(monkeypatch):
    progress, memory = patched(monkeypatch, provider, "LoopsProgress"), mock_of(MemoryState)
    assert provider.thread_progress(memory) is progress.return_value
    progress.assert_called_once_with(memory, provider.RepeatedState, provider.GrowingPace)


def test_the_grid_executor_follows_the_planner(monkeypatch):
    planner = patched(monkeypatch, provider, "execution_planner")
    executor = patched(monkeypatch, provider, "GridExecutor")
    assert provider.grid_executor() is executor.return_value
    executor.assert_called_once_with(planner.return_value)


@pytest.fixture
def specs(monkeypatch):
    return patched(monkeypatch, provider, "DeviceSpecs")


@pytest.fixture
def device(monkeypatch):
    return patched(monkeypatch, provider, "SimDevice",
                   return_value=mock_of(SimDevice, device_type=DeviceType.SIMULATOR))


def test_the_platform_has_one_simulated_device(monkeypatch, specs, device):
    monkeypatch.setattr(provider.os, "cpu_count", lambda: None)
    monkeypatch.setattr(provider.os, "sysconf", {"SC_PAGE_SIZE": 4096,
                                                 "SC_PHYS_PAGES": 1 << 18}.get)
    platform = SimPlatform()
    assert platform.get_devices() == [device.return_value]
    device.assert_called_once_with(platform, 0, specs.return_value)
    described = specs.call_args.kwargs
    assert described["device_type"] is DeviceType.SIMULATOR
    assert (described["compute_units"], described["global_memory"]) == (1, 1 << 30)
    assert described["max_block_dims"] is provider.MAX_BLOCK_DIMS


def memory_of_the_simulator(specs):
    SimPlatform().get_devices()
    return specs.call_args.kwargs["global_memory"]


@pytest.mark.parametrize("error", [AttributeError, ValueError, OSError])
def test_the_memory_is_unknown_when_the_system_does_not_tell(monkeypatch, error, specs, device):
    def sysconf(name):
        raise error(name)
    monkeypatch.setattr(provider.os, "sysconf", sysconf)
    assert memory_of_the_simulator(specs) == 0


def test_the_memory_is_that_of_the_pages(monkeypatch, specs, device):
    monkeypatch.setattr(provider.os, "sysconf", {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 2}.get)
    assert memory_of_the_simulator(specs) == 8192


def test_a_device_drives_a_grid_executor(monkeypatch):
    executor = patched(monkeypatch, provider, "grid_executor")
    driver = patched(monkeypatch, provider, "SimDriver")
    device = SimDevice(mock_of(SimPlatform), 0, mock_of(DeviceInfo))
    assert device.create_driver() is driver.return_value
    driver.assert_called_once_with(device, executor.return_value)


def test_the_provider_gives_the_platform_of_the_simulator(monkeypatch):
    platform = patched(monkeypatch, provider, "SimPlatform")
    assert issubclass(SimProvider, PlatformProvider) and SimProvider.backend == "sim"
    assert SimProvider()._discover_platforms() == [platform.return_value]
