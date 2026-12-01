"""Public host-side functions (same names and signatures as ``numba.cuda``)."""

from __future__ import annotations

from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .compiler import DIALECTS
from .compiler.dialects import Dialect
from .compiler import types as T
from .core.device import Device, DeviceType, Platform
from .core.memory import DeviceArray
from .core.registry import DeviceSpec
from .core.report import describe
from .core.scope import DeviceScope
from .core.session import Session, get_session
from .core.streams import Event, Stream, event_elapsed_time  # noqa: F401 (re-export)
from .errors import DeviceNotFoundError, UnigpuError


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def _driver():
    """Find the driver of the current device.

    :return: the driver, created on first use.
    """
    return get_session().driver()


def to_device(obj: Any, stream: Any = 0, copy: bool = True,
              to: Optional[DeviceArray] = None) -> DeviceArray:
    """Copy a NumPy array to device memory (``cudaMemcpy`` host → GPU).

    :param obj: NumPy array, or anything that NumPy converts to an array.
    :param stream: stream on which to copy (0: default stream).
    :param copy: if false, only allocate an array of the same shape and type.
    :param to: existing device array to copy into.
    :return: the new device array, or ``to``.
    """
    return _copy_into(to, obj, stream) if to is not None else _new_array(obj, stream, copy)


def _copy_into(to: DeviceArray, obj: Any, stream: Any) -> DeviceArray:
    """Copy into an existing array.

    :param to: destination.
    :param obj: source, on the host or on the device.
    :param stream: stream on which to copy.
    :return: the destination.
    """
    to.copy_to_device(obj, stream)
    return to


def _new_array(obj: Any, stream: Any, copy: bool) -> DeviceArray:
    """Allocate an array of the shape and the type of a host one.

    :param obj: NumPy array, or anything that NumPy converts to an array.
    :param stream: stream on which to copy.
    :param copy: if false, leave the new array uninitialized.
    :return: the new device array.
    """
    host = np.asarray(obj)
    if not copy:
        return _driver().device_array(host.shape, host.dtype)
    return _driver().to_device(host, stream)


def device_array(shape: Any, dtype: Any = np.float64, strides: Any = None,
                 order: str = "C", stream: Any = 0) -> DeviceArray:
    """Allocate an uninitialized array on the device (``cudaMalloc``).

    As in numba, the default type is ``float64``; only C order is
    supported.

    :param shape: an integer or a tuple of integers.
    :param dtype: any NumPy type.
    :param strides: must stay ``None``.
    :param order: must stay ``"C"``.
    :param stream: accepted for compatibility with numba and ignored.
    :return: the new device array.
    :raises UnigpuError: for another order, or if ``strides`` is given.
    """
    return _driver().device_array(shape, _in_c_order(dtype, strides, order))


def _in_c_order(dtype: Any, strides: Any, order: str) -> Any:
    """Check that the layout asked is the C order.

    :param dtype: type given by the user.
    :param strides: strides given by the user.
    :param order: order given by the user.
    :return: ``dtype``, unchanged.
    :raises UnigpuError: if it is another layout.
    """
    if order != "C" or strides is not None:
        raise UnigpuError("only contiguous arrays in C order are supported")
    return dtype


def device_array_like(ary: Any, stream: Any = 0) -> DeviceArray:
    """Allocate an uninitialized array with the same shape and type as another one.

    :param ary: array, on the host or on the device.
    :param stream: accepted for compatibility with numba and ignored.
    :return: the new device array.
    """
    return _driver().device_array(ary.shape, ary.dtype)


def synchronize() -> None:
    """Wait until every command of the current device has completed."""
    _driver().synchronize()


# ---------------------------------------------------------------------------
# Streams and events
# ---------------------------------------------------------------------------
def stream() -> Stream:
    """Create a new stream (command queue) on the current device.

    :return: the new stream, to use with the arrays of this device only.
    """
    return _driver().create_stream()


def default_stream() -> Stream:
    """Give the default stream of the current device.

    :return: the stream that ``0`` designates.
    """
    return _driver().default_stream


def event(timing: bool = True) -> Event:
    """Create an event (to synchronize or to time).

    :param timing: is the event used to measure durations?
    :return: the new event, to record with ``record()``.
    """
    return _driver().create_event(timing)


# ---------------------------------------------------------------------------
# Platforms and devices
# ---------------------------------------------------------------------------
def get_platforms() -> List[Platform]:
    """List the platforms available on this machine (``clGetPlatformIDs``).

    :return: platforms, grouped by backend.
    """
    return get_session().registry.get_platforms()


def list_devices(device_type: DeviceType = DeviceType.ALL) -> List[Device]:
    """List the available devices, across all platforms.

    :param device_type: types to keep.
    :return: devices of these types, in the order of the platforms.
    """
    return get_session().registry.list_devices(device_type)


def select_device(spec: DeviceSpec) -> Device:
    """Choose the current device.

    :param spec: a ``Device``, its rank in ``list_devices()``, a ``DeviceType``, or a string
        ``"opencl"``, ``"cuda:1"``, ``"opencl:0:1"``, ``"sim"``...
    :return: the chosen device.
    :raises DeviceNotFoundError: if no device matches.
    """
    return get_session().select_device(spec)


def get_current_device() -> Device:
    """Give the current device (chosen automatically on first use).

    :return: the device that the kernels and the new arrays use.
    :raises DeviceNotFoundError: if no device is available.
    """
    return get_session().current_device()


def close() -> None:
    """Close the open drivers and forget the chosen device."""
    get_session().close()


def is_available() -> bool:
    """Tell whether a real device (other than the simulator) is available.

    :return: true if there is at least one.
    """
    return any(d.device_type != DeviceType.SIMULATOR for d in list_devices())


def detect() -> bool:
    """Print the detected platforms and devices.

    :return: true if there is at least one device.
    """
    session = get_session()
    print(describe(session.registry))
    try:
        print(f"Current device: {session.current_device()!r}")
    except DeviceNotFoundError:
        return False
    return True


def device_scope(device: Device) -> DeviceScope:
    """Make a device current inside a ``with device_scope(device):`` block.

    :param device: device of the block.
    :return: context manager that gives the device.
    """
    return DeviceScope(device, get_session())


class DeviceList(Sequence):
    """List of devices (``cuda.gpus``); ``gpus.current`` is the current device.

    Each element is a :class:`DeviceScope`: ``with gpus[1]:`` temporarily
    makes device 1 the current one, ``gpus[1].name`` is the name of the device.

    :param session: gives the session whose devices are listed.
    """

    def __init__(self, session: Callable[[], Session]):
        """Keep the function: the session is only created when the list is read."""
        self._session = session

    def _devices(self) -> List[Device]:
        """List the devices of the session, as they are now.

        :return: devices, across all platforms.
        """
        return self._session().registry.list_devices()

    def __getitem__(self, index: int) -> DeviceScope:  # type: ignore[override]
        """Select a device by its rank.

        :param index: rank of the device.
        :return: the device, which a ``with`` block can make current.
        """
        return DeviceScope(self._devices()[index], self._session())

    def __len__(self) -> int:
        """Count the devices.

        :return: number of devices, across all platforms.
        """
        return len(self._devices())

    def __iter__(self) -> Iterator[DeviceScope]:
        """Go through the devices.

        :return: each device, which a ``with`` block can make current.
        """
        return (DeviceScope(device, self._session()) for device in self._devices())

    @property
    def current(self) -> Device:
        """Current device of the session."""
        return self._session().current_device()

    def __repr__(self) -> str:
        """Show the devices.

        :return: text between angle brackets.
        """
        return f"<DeviceList {self._devices()!r}>"


gpus = DeviceList(get_session)


# ---------------------------------------------------------------------------
# Translation without a device
# ---------------------------------------------------------------------------
def translate(kernel: Any, *args: Any, target: str = "opencl") -> str:
    """Translate a kernel to OpenCL C or Metal, **without any device**.

    The arguments only serve to determine the types (NumPy arrays or scalars); without arguments,
    the first declared signature is used ::

        print(unigpu.translate(addition, a, b, c, target="metal"))

    :param kernel: kernel made by ``@jit``.
    :param args: example arguments.
    :param target: ``"opencl"`` or ``"metal"``.
    :return: the generated code.
    :raises ValueError: for another target.
    :raises UnigpuError: without example arguments nor declared signature.
    """
    from .compiler import translate as translate_program

    dialect = _dialect(target)
    argtypes = _argument_types(kernel, args, dialect.default_float)
    return translate_program(kernel.py_func, argtypes, dialect).source


def _dialect(target: str) -> Dialect:
    """Find the dialect of a target, whose floats are ``float64`` by default.

    :param target: name given by the user.
    :return: the new dialect.
    :raises ValueError: for an unknown target.
    """
    try:
        return DIALECTS[target](default_float=T.FLOAT64)
    except KeyError:
        raise ValueError(f"unknown target: {target!r} "
                         f"(targets: {', '.join(DIALECTS)})") from None


def _argument_types(kernel: Any, args: Sequence[Any], default_float: Any) -> Tuple[Any, ...]:
    """Find the types of the arguments of a kernel.

    :param kernel: kernel made by ``@jit``.
    :param args: example arguments.
    :param default_float: type given to the Python floats.
    :return: types of the example arguments, otherwise of the first declared signature.
    :raises UnigpuError: if there are neither arguments nor signature.
    """
    if args:
        return kernel.argument_types(args, default_float)
    if kernel.signatures:
        return kernel.signatures[0].args
    raise UnigpuError("translate(): give example arguments or declare a "
                      "signature in @jit(...)")
