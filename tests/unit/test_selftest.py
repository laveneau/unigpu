"""The self-test runner: its checks, their report and the entry point (unit: the public
functions, the clock, the platform, the devices and the checks are mocked)."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

from unigpu import api as public
from unigpu import selftest
from unigpu.core.device import Device
from unigpu.selftest import CheckResult, TimedCheck

from .mocks import mock_of, realizes


@pytest.fixture
def api(monkeypatch):
    api = create_autospec(public)
    monkeypatch.setattr(selftest, "api", api)
    return api


@pytest.fixture
def clock(monkeypatch):
    """The clock moves a quarter of a second per reading."""
    readings = iter(range(100))
    monkeypatch.setattr(selftest, "time", SimpleNamespace(
        perf_counter=lambda: next(readings) / 4))


def passing():
    """``atomic.add`` on floats.

    Details that are not shown.
    """


def failing():
    raise ValueError("wrong result\nat index 3")


def test_a_check_passes_without_error():
    assert realizes(TimedCheck, CheckResult)
    assert TimedCheck("vector addition", None, 0.1).ok
    assert not TimedCheck("vector addition", "AssertionError", 0.1).ok


def test_the_checks_run_on_the_device_and_are_reported(api, clock):
    device, lines = mock_of(Device, name="GPU", key="opencl:0:0"), []
    results = selftest.run_checks(device, [passing, failing], lines.append)
    api.device_scope.assert_called_once_with(device)
    assert results == [TimedCheck("atomic.add on floats.", None, 0.25),
                       TimedCheck("failing", "ValueError: wrong result\nat index 3", 0.25)]
    assert lines == ["Self-test of GPU [opencl:0:0]",
                     "  [OK  ] atomic.add on floats. (0.25 s)",
                     "  [FAIL] failing (0.25 s)",
                     "          ValueError: wrong result\n          at index 3",
                     "1/2 checks passed on GPU"]


def test_the_environment_names_the_versions_and_the_machine(monkeypatch):
    monkeypatch.setattr(selftest, "platform", SimpleNamespace(python_version=lambda: "3.12.1",
                                                              machine=lambda: "iPad16,3"))
    monkeypatch.setattr(selftest, "sys", SimpleNamespace(platform="ios"))
    monkeypatch.setattr(selftest, "np", SimpleNamespace(__version__="2.4.0"))
    assert selftest.describe_environment() == \
        f"unigpu {selftest.__version__} — Python 3.12.1 (ios, iPad16,3) — NumPy 2.4.0"


@pytest.fixture
def runner(monkeypatch):
    """The checks run on each device: the runner is mocked, its results all pass."""
    run = Mock(return_value=[TimedCheck("check", None, 0.1)])
    monkeypatch.setattr(selftest, "run_checks", run)
    monkeypatch.setattr(selftest, "describe_environment", lambda: "environment")
    return run


def test_the_entry_point_tests_the_current_device(api, runner, capsys):
    assert selftest.main([]) == 0
    runner.assert_called_once_with(api.get_current_device.return_value)
    assert capsys.readouterr().out == "environment\n"


def test_the_entry_point_tests_a_chosen_device(api, runner):
    selftest.main(["metal"])
    api.select_device.assert_called_once_with("metal")
    runner.assert_called_once_with(api.select_device.return_value)


def test_the_entry_point_tests_every_device(api, runner):
    api.list_devices.return_value = ["GPU", "CPU"]
    selftest.main(["all"])
    assert [c.args for c in runner.call_args_list] == [("GPU",), ("CPU",)]


def test_the_entry_point_reads_the_command_line(monkeypatch, api, runner):
    monkeypatch.setattr(selftest, "sys", SimpleNamespace(argv=["selftest", "cuda"]))
    selftest.main()
    api.select_device.assert_called_once_with("cuda")


def test_the_entry_point_fails_if_a_check_fails(api, runner):
    api.list_devices.return_value = ["GPU", "CPU"]
    runner.side_effect = [[TimedCheck("check", "error", 0.1)], [TimedCheck("check", None, 0.1)]]
    assert selftest.main(["all"]) == 1
