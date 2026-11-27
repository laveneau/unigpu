"""Unit tests of the preparation of the arguments: the memory manager, the device
arrays and the stream are mocks."""

import numpy as np
import pytest

from unigpu.core.arguments import MAX_EXTENT, PreparedArguments, prepare_arguments
from unigpu.core.driver import MemoryManager
from unigpu.core.memory import DeviceArray
from unigpu.core.streams import Stream
from unigpu.errors import LaunchError, UnigpuError, UnigpuPerformanceWarning

from ..mocks import mock_of


@pytest.fixture
def stream():
    return mock_of(Stream)


@pytest.fixture
def manager():
    manager = mock_of(MemoryManager)
    manager.own.side_effect = lambda array: array
    return manager


def device_array(shape=(4,)):
    return mock_of(DeviceArray, shape=shape)


class TestPrepareArguments:
    def test_device_arrays_are_checked_by_the_manager(self, manager, stream):
        array, checked = device_array(), device_array()
        manager.own.side_effect = None
        manager.own.return_value = checked
        prepared = prepare_arguments(manager, [array], stream)
        manager.own.assert_called_once_with(array)
        assert prepared.values == [checked] and prepared.writebacks == []

    @pytest.mark.parametrize("scalar", [True, 3, 2.5, np.float32(1.5), np.int64(7)])
    def test_scalars_pass_by_value(self, manager, stream, scalar):
        assert prepare_arguments(manager, [scalar], stream).values == [scalar]
        manager.to_device.assert_not_called()

    def test_host_arrays_are_transferred_then_copied_back(self, manager, stream):
        host, transferred = np.zeros(4), device_array()
        manager.to_device.return_value = transferred
        with pytest.warns(UnigpuPerformanceWarning, match="copied to the device"):
            prepared = prepare_arguments(manager, [host], stream)
        manager.to_device.assert_called_once_with(host, stream)
        assert prepared.values == [transferred]
        assert prepared.writebacks == [(host, transferred)]

    def test_other_arguments_are_refused(self, manager, stream):
        with pytest.raises(UnigpuError, match="argument 1 has an unsupported type: list"):
            prepare_arguments(manager, [1, [1, 2]], stream)

    @pytest.mark.parametrize("shape", [(MAX_EXTENT + 1,), (2, MAX_EXTENT + 1)])
    def test_too_large_dimensions_are_refused(self, manager, stream, shape):
        with pytest.raises(LaunchError, match="too large"):
            prepare_arguments(manager, [device_array(shape)], stream)

    def test_the_largest_dimension_is_accepted(self, manager, stream):
        array = device_array((MAX_EXTENT,))
        assert prepare_arguments(manager, [array], stream).values == [array]


class TestPreparedArguments:
    def test_finish_copies_the_host_arrays_back(self, stream):
        host, device = np.zeros(4), device_array()
        PreparedArguments([device], [(host, device)]).finish(stream)
        device.copy_to_host.assert_called_once_with(host, stream)

    def test_finish_leaves_the_read_only_host_arrays(self, stream):
        host, device = np.zeros(4), device_array()
        host.flags.writeable = False
        PreparedArguments([device], [(host, device)]).finish(stream)
        device.copy_to_host.assert_not_called()
