"""Unit tests of Buffer and ContiguousDeviceArray: the memory manager, the buffers,
the streams and the layouts are mocks."""

import numpy as np
import pytest

from unigpu.core.device import Device
from unigpu.core.driver import MemoryManager
from unigpu.core.layout import ArrayLayout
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


def layout_of(shape, dtype=np.float32):
    """Mock of the layout of a NumPy array of this shape and type."""
    model = np.empty(shape, dtype)
    return mock_of(ArrayLayout, shape=model.shape, dtype=model.dtype, ndim=model.ndim,
                   size=model.size, itemsize=model.itemsize, nbytes=model.nbytes,
                   strides=model.strides)


def array(manager, shape, dtype=np.float32, nbytes=None):
    layout = layout_of(shape, dtype)
    return ContiguousDeviceArray(manager, buffer_of(layout.nbytes if nbytes is None else nbytes),
                                 layout)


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
            "driver", "buffer", "layout", "device", "__len__", "is_c_contiguous",
            "copy_to_host", "copy_to_device", "reshape", "ravel", "view"}
        assert issubclass(ContiguousDeviceArray, DeviceArray)

    @pytest.mark.parametrize("name", [
        "shape", "dtype", "ndim", "size", "itemsize", "nbytes", "strides"])
    def test_the_properties_of_numpy_are_those_of_the_layout(self, name):
        layout = mock_of(ArrayLayout, **{name: "value"})
        array = realization_of(DeviceArray, properties={
            "driver": None, "buffer": None, "layout": layout, "device": None})
        assert getattr(array, name) == "value"


class TestProperties:
    def test_those_of_the_layout(self, manager):
        layout = layout_of((2, 3), np.int16)
        a = ContiguousDeviceArray(manager, buffer_of(12), layout)
        assert a.layout is layout and (a.shape, len(a)) == ((2, 3), 2)
        assert a.is_c_contiguous() and a.dtype == np.int16

    def test_a_scalar_has_no_length(self, manager):
        with pytest.raises(TypeError):
            len(array(manager, ()))

    def test_the_device_is_that_of_the_manager(self, manager):
        a = array(manager, (2, 3))
        assert a.device is manager.device
        assert repr(a) == "<DeviceArray shape=(2, 3) dtype=float32 on fake:0:0>"

    def test_an_array_larger_than_its_buffer_is_refused(self, manager):
        with pytest.raises(ValueError, match="exceeds"):
            array(manager, (3,), nbytes=8)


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
        ((3, -1), (3, -1)), (((2, 6),), (2, 6)), ((-1,), (-1,))])
    def test_reshape_shares_the_buffer_with_the_reshaped_layout(self, manager, arguments,
                                                                 shape):
        a = array(manager, (12,))
        a.layout.reshaped.return_value = reshaped = layout_of((3, 4))
        view = a.reshape(*arguments)
        a.layout.reshaped.assert_called_once_with(shape)
        assert isinstance(view, ContiguousDeviceArray) and view.layout is reshaped
        assert view.buffer is a.buffer and view.driver is manager

    def test_ravel_is_the_reshape_to_one_dimension(self, manager):
        a = array(manager, (3, 4))
        a.layout.reshaped.return_value = layout_of((12,))
        assert a.ravel().shape == (12,)
        a.layout.reshaped.assert_called_once_with((12,))

    def test_view_shares_the_buffer_with_the_viewed_layout(self, manager):
        a = array(manager, (2, 4))
        a.layout.viewed_as.return_value = viewed = layout_of((2, 16), np.int8)
        view = a.view(np.int8)
        a.layout.viewed_as.assert_called_once_with(np.int8)
        assert isinstance(view, ContiguousDeviceArray) and view.layout is viewed
        assert view.buffer is a.buffer and view.driver is manager
