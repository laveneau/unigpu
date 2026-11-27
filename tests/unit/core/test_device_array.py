"""Unit tests of Buffer and ContiguousDeviceArray: the memory manager, the buffers
and the streams are mocks."""

import numpy as np
import pytest

from unigpu.core.device import Device
from unigpu.core.driver import MemoryManager
from unigpu.core.memory import Buffer, ContiguousDeviceArray, DeviceArray
from unigpu.core.streams import Stream

from ..mocks import mock_of, realization_of


@pytest.fixture
def stream():
    return mock_of(Stream)


@pytest.fixture
def manager(stream):
    manager = mock_of(MemoryManager, device=mock_of(Device, key="fake:0:0"))
    manager.resolve_stream.return_value = stream
    return manager


def buffer_of(nbytes):
    return mock_of(Buffer, nbytes=nbytes)


def array(manager, shape, dtype=np.float32, nbytes=None):
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    return ContiguousDeviceArray(manager, buffer_of(size if nbytes is None else nbytes),
                                 shape, dtype)


def fill_with(values):
    """Answer of Buffer.read: the bytes of ``values``."""
    def read(out, stream):
        out[:] = np.ascontiguousarray(values).reshape(-1).view(np.uint8)
    return read


class TestBuffer:
    def test_knows_its_size_in_bytes(self):
        buffer = realization_of(Buffer, np.int64(8))
        assert buffer.nbytes == 8 and type(buffer.nbytes) is int


class TestDeviceArray:
    def test_is_an_interface(self):
        assert DeviceArray.__abstractmethods__ >= {
            "driver", "buffer", "shape", "dtype", "ndim", "size", "itemsize", "nbytes",
            "strides", "device", "__len__", "is_c_contiguous", "copy_to_host",
            "copy_to_device", "reshape", "ravel", "view"}
        assert issubclass(ContiguousDeviceArray, DeviceArray)


class TestProperties:
    def test_those_of_numpy(self, manager):
        a = array(manager, (2, 3), np.int16)
        assert (a.shape, a.ndim, a.size, a.itemsize, a.nbytes, a.strides, len(a)) == \
            ((2, 3), 2, 6, 2, 12, (6, 2), 2)
        assert a.is_c_contiguous() and a.dtype == np.int16

    def test_an_integer_shape_is_one_dimensional(self, manager):
        assert array(manager, 5).shape == (5,)

    def test_a_scalar_has_no_length(self, manager):
        with pytest.raises(TypeError):
            len(array(manager, ()))

    def test_the_device_is_that_of_the_manager(self, manager):
        a = array(manager, (2, 3))
        assert a.device is manager.device
        assert repr(a) == "<DeviceArray shape=(2, 3) dtype=float32 on fake:0:0>"

    @pytest.mark.parametrize("shape, nbytes, message", [
        ((-1,), 8, "negative"), ((3,), 8, "exceeds")])
    def test_invalid_arrays_are_refused(self, manager, shape, nbytes, message):
        with pytest.raises(ValueError, match=message):
            array(manager, shape, nbytes=nbytes)


class TestCopyToHost:
    def test_reads_the_buffer_on_the_stream_of_the_manager(self, manager, stream):
        a = array(manager, (2, 2))
        a.buffer.read.side_effect = fill_with(np.arange(4, dtype=np.float32))
        result = a.copy_to_host(stream="mine")
        manager.resolve_stream.assert_called_once_with("mine")
        assert a.buffer.read.call_args.args[1] is stream
        np.testing.assert_array_equal(result, [[0, 1], [2, 3]])
        assert result.dtype == np.float32

    def test_reads_directly_into_a_contiguous_destination(self, manager):
        a = array(manager, (4,))
        destination = np.zeros(4, np.float32)
        a.buffer.read.side_effect = fill_with(np.ones(4, np.float32))
        assert a.copy_to_host(destination) is destination
        assert np.shares_memory(a.buffer.read.call_args.args[0], destination)
        np.testing.assert_array_equal(destination, 1)

    def test_fills_a_strided_destination_through_a_copy(self, manager):
        a = array(manager, (4,))
        destination = np.zeros(8, np.float32)[::2]
        a.buffer.read.side_effect = fill_with(np.full(4, 7, np.float32))
        assert a.copy_to_host(destination) is destination
        assert not np.shares_memory(a.buffer.read.call_args.args[0], destination)
        np.testing.assert_array_equal(destination, 7)

    def test_never_gives_a_read_only_destination_to_the_buffer(self, manager):
        a = array(manager, (4,))
        destination = np.zeros(4, np.float32)
        destination.flags.writeable = False
        with pytest.raises(ValueError, match="read-only"):  # refused by NumPy, at the end
            a.copy_to_host(destination)
        assert not np.shares_memory(a.buffer.read.call_args.args[0], destination)

    @pytest.mark.parametrize("destination", [
        np.zeros(3, np.float32), np.zeros(4, np.float64)])
    def test_refuses_an_incompatible_destination(self, manager, destination):
        a = array(manager, (4,))
        with pytest.raises(ValueError, match="incompatible destination"):
            a.copy_to_host(destination)
        a.buffer.read.assert_not_called()

    def test_an_empty_array_reads_nothing(self, manager):
        a = array(manager, (0,), nbytes=4)
        assert a.copy_to_host().shape == (0,)
        a.buffer.read.assert_not_called()


class TestCopyToDevice:
    def test_writes_the_converted_host_data_on_the_stream(self, manager, stream):
        a = array(manager, (2, 2))
        a.copy_to_device(np.arange(4).reshape(2, 2)[:, ::-1], stream="mine")
        manager.resolve_stream.assert_called_once_with("mine")
        data, on = a.buffer.write.call_args.args
        assert on is stream and data.dtype == np.uint8
        np.testing.assert_array_equal(data.view(np.float32), [1, 0, 3, 2])

    def test_refuses_another_shape(self, manager):
        a = array(manager, (4,))
        with pytest.raises(ValueError, match="incompatible shape"):
            a.copy_to_device(np.zeros(5))
        a.buffer.write.assert_not_called()

    def test_copies_another_device_array_buffer_to_buffer(self, manager, stream):
        a, b = array(manager, (4,)), array(manager, (2, 2))
        a.copy_to_device(b)
        a.buffer.copy_from.assert_called_once_with(b.buffer, stream)

    def test_refuses_an_array_of_another_manager(self, manager):
        other = mock_of(MemoryManager)
        with pytest.raises(ValueError, match="different devices"):
            array(manager, (4,)).copy_to_device(array(other, (4,)))

    def test_refuses_an_array_of_another_size(self, manager):
        with pytest.raises(ValueError, match="incompatible size"):
            array(manager, (4,)).copy_to_device(array(manager, (5,)))

    def test_empty_arrays_copy_nothing(self, manager):
        a = array(manager, (0,), nbytes=4)
        a.copy_to_device(array(manager, (0,), nbytes=4))
        a.copy_to_device(np.zeros(0))
        a.buffer.copy_from.assert_not_called()
        a.buffer.write.assert_not_called()


class TestViews:
    @pytest.mark.parametrize("arguments, shape", [
        ((3, -1), (3, 4)), (((2, 6),), (2, 6)), ((-1,), (12,))])
    def test_reshape_shares_the_buffer(self, manager, arguments, shape):
        a = array(manager, (12,))
        view = a.reshape(*arguments)
        assert view.shape == shape
        assert isinstance(view, ContiguousDeviceArray)
        assert view.buffer is a.buffer and view.driver is manager and view.dtype == a.dtype

    @pytest.mark.parametrize("shape, message", [
        ((-1, -1), "only one"), ((5, -1), "cannot reshape"), ((0, -1), "cannot reshape"),
        ((5,), "cannot reshape")])
    def test_reshape_refuses_impossible_shapes(self, manager, shape, message):
        with pytest.raises(ValueError, match=message):
            array(manager, (12,)).reshape(shape)

    def test_ravel(self, manager):
        a = array(manager, (3, 4))
        view = a.ravel()
        assert isinstance(view, ContiguousDeviceArray)
        assert view.shape == (12,) and view.buffer is a.buffer

    @pytest.mark.parametrize("shape, dtype, expected", [
        ((2, 4), np.int8, (2, 16)), ((2, 4), np.float64, (2, 2)), ((), np.int16, (2,))])
    def test_view_reinterprets_the_last_dimension(self, manager, shape, dtype, expected):
        a = array(manager, shape)
        view = a.view(dtype)
        assert isinstance(view, ContiguousDeviceArray)
        assert view.shape == expected and view.dtype == dtype and view.buffer is a.buffer

    def test_view_refuses_an_incompatible_type(self, manager):
        with pytest.raises(ValueError, match="not compatible"):
            array(manager, (3,)).view(np.float64)
