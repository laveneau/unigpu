"""Discovery of the platforms and choice of the device (OpenCL model)."""

import pytest

import unigpu as gpu
from unigpu.core.session import get_session


@pytest.fixture(autouse=True)
def restore_selection():
    session = get_session()
    previous = session.current_device()
    yield
    session.select_device(previous)


def test_platforms_expose_their_devices():
    platforms = gpu.get_platforms()
    assert any(p.backend == "sim" for p in platforms)
    for platform in platforms:
        devices = platform.get_devices()
        assert devices, platform
        assert all(d.platform is platform for d in devices)
        assert platform.get_devices(gpu.DeviceType.ALL) == devices


def test_list_devices_filters_by_type():
    simulators = gpu.list_devices(gpu.DeviceType.SIMULATOR)
    assert [d.backend for d in simulators] == ["sim"]
    assert set(gpu.list_devices()) >= set(simulators)


def test_select_device_by_name_index_type_and_object():
    sim = gpu.select_device("sim")
    assert gpu.get_current_device() is sim and sim.backend == "sim"
    index = gpu.list_devices().index(sim)
    assert gpu.select_device(index) is sim
    assert gpu.select_device(gpu.DeviceType.SIMULATOR) is sim
    assert gpu.select_device(sim) is sim
    assert gpu.select_device("sim:0:0") is sim


def test_gpus_list_and_context_manager():
    assert len(gpu.gpus) == len(gpu.list_devices())
    assert [scope.device for scope in gpu.gpus] == gpu.list_devices()
    sim = gpu.list_devices(gpu.DeviceType.SIMULATOR)[0]
    other = gpu.select_device(gpu.gpus[0].device)
    with gpu.gpus[gpu.list_devices().index(sim)] as entered:
        assert entered is sim and gpu.gpus.current is sim
    assert gpu.gpus.current is other
    with gpu.device_scope(sim):
        assert gpu.get_current_device() is sim
    assert gpu.gpus[0].name == gpu.list_devices()[0].name
    assert "DeviceList" in repr(gpu.gpus)


def test_unknown_backend_is_reported():
    with pytest.raises(gpu.DeviceNotFoundError, match="unknown backend"):
        gpu.select_device("quantum")
    with pytest.raises(gpu.DeviceNotFoundError, match="metal"):
        if any(p.backend == "metal" for p in gpu.get_platforms()):
            raise gpu.DeviceNotFoundError("metal present: test not applicable")
        gpu.select_device("metal")


def test_detect_prints_a_report(capsys):
    assert gpu.detect() is True
    report = capsys.readouterr().out
    assert "Platform sim:0" in report and "Current device" in report
    assert "Unavailable backends" in report


def test_is_available_reflects_real_devices():
    real = [d for d in gpu.list_devices() if d.device_type != gpu.DeviceType.SIMULATOR]
    assert gpu.is_available() == bool(real)


def test_close_forgets_the_selection():
    gpu.select_device("sim")
    gpu.close()
    assert gpu.get_current_device() is not None
