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
    return get_session().driver()


def to_device(obj: Any, stream: Any = 0, copy: bool = True,
              to: Optional[DeviceArray] = None) -> DeviceArray:
    """Copy a NumPy array to device memory (``cudaMemcpy`` host → GPU).

    :param copy: if false, only allocate an array of the same shape and type.
    :param to: existing device array to copy into.
    """
    return _copy_into(to, obj, stream) if to is not None else _new_array(obj, stream, copy)


def _copy_into(to: DeviceArray, obj: Any, stream: Any) -> DeviceArray:
    to.copy_to_device(obj, stream)
    return to


def _new_array(obj: Any, stream: Any, copy: bool) -> DeviceArray:
    """Array of the shape and the type of ``obj``, holding a copy of it if ``copy``."""
    host = np.asarray(obj)
    if not copy:
        return _driver().device_array(host.shape, host.dtype)
    return _driver().to_device(host, stream)


def device_array(shape: Any, dtype: Any = np.float64, strides: Any = None,
                 order: str = "C", stream: Any = 0) -> DeviceArray:
    """Allocate an uninitialized array on the device (``cudaMalloc``).

    As in numba, the default type is ``float64``; only C order is
    supported.
    """
    return _driver().device_array(shape, _in_c_order(dtype, strides, order))


def _in_c_order(dtype: Any, strides: Any, order: str) -> Any:
    """``dtype``, once checked that the layout asked is the C order."""
    if order != "C" or strides is not None:
        raise UnigpuError("only contiguous arrays in C order are supported")
    return dtype


def device_array_like(ary: Any, stream: Any = 0) -> DeviceArray:
    """Allocate an array with the same shape and type as ``ary``."""
    return _driver().device_array(ary.shape, ary.dtype)


def synchronize() -> None:
    """Wait until every command of the current device has completed."""
    _driver().synchronize()


# ---------------------------------------------------------------------------
# Streams and events
# ---------------------------------------------------------------------------
def stream() -> Stream:
    """Create a new stream (command queue) on the current device."""
    return _driver().create_stream()


def default_stream() -> Stream:
    """Default stream of the current device."""
    return _driver().default_stream


def event(timing: bool = True) -> Event:
    """Create an event (to synchronize or to time)."""
    return _driver().create_event(timing)


# ---------------------------------------------------------------------------
# Platforms and devices
# ---------------------------------------------------------------------------
def get_platforms() -> List[Platform]:
    """Platforms available on this machine (``clGetPlatformIDs``)."""
    return get_session().registry.get_platforms()


def list_devices(device_type: DeviceType = DeviceType.ALL) -> List[Device]:
    """Available devices, across all platforms."""
    return get_session().registry.list_devices(device_type)


def select_device(spec: DeviceSpec) -> Device:
    """Choose the current device.

    ``spec``: a :class:`Device`, its rank in :func:`list_devices`, a
    :class:`DeviceType`, or a string ``"opencl"``, ``"cuda:1"``,
    ``"opencl:0:1"``, ``"sim"``...
    """
    return get_session().select_device(spec)


def get_current_device() -> Device:
    """Current device (chosen automatically on first use)."""
    return get_session().current_device()


def close() -> None:
    """Close the open drivers and forget the chosen device."""
    get_session().close()


def is_available() -> bool:
    """True if a real device (other than the simulator) is available."""
    return any(d.device_type != DeviceType.SIMULATOR for d in list_devices())


def detect() -> bool:
    """Print the detected platforms and devices; true if there is at least one."""
    session = get_session()
    print(describe(session.registry))
    try:
        print(f"Current device: {session.current_device()!r}")
    except DeviceNotFoundError:
        return False
    return True


def device_scope(device: Device) -> DeviceScope:
    """``with device_scope(device):`` makes ``device`` current inside the block."""
    return DeviceScope(device, get_session())


class DeviceList(Sequence):
    """List of devices (``cuda.gpus``); ``gpus.current`` is the current device.

    Each element is a :class:`DeviceScope`: ``with gpus[1]:`` temporarily
    makes device 1 the current one, ``gpus[1].name`` is the name of the device.

    :param session: gives the session whose devices are listed.
    """

    def __init__(self, session: Callable[[], Session]):
        self._session = session

    def _devices(self) -> List[Device]:
        return self._session().registry.list_devices()

    def __getitem__(self, index: int) -> DeviceScope:  # type: ignore[override]
        return DeviceScope(self._devices()[index], self._session())

    def __len__(self) -> int:
        return len(self._devices())

    def __iter__(self) -> Iterator[DeviceScope]:
        return (DeviceScope(device, self._session()) for device in self._devices())

    @property
    def current(self) -> Device:
        return self._session().current_device()

    def __repr__(self) -> str:
        return f"<DeviceList {self._devices()!r}>"


gpus = DeviceList(get_session)


# ---------------------------------------------------------------------------
# Translation without a device
# ---------------------------------------------------------------------------
def translate(kernel: Any, *args: Any, target: str = "opencl") -> str:
    """OpenCL C or Metal code of a kernel, **without any device**.

    The arguments only serve to determine the types (NumPy arrays or
    scalars); without arguments, the first declared signature is used ::

        print(unigpu.translate(addition, a, b, c, target="metal"))
    """
    from .compiler import translate as translate_program

    dialect = _dialect(target)
    argtypes = _argument_types(kernel, args, dialect.default_float)
    return translate_program(kernel.py_func, argtypes, dialect).source


def _dialect(target: str) -> Dialect:
    """Dialect of ``target``, whose floats are ``float64`` by default."""
    try:
        return DIALECTS[target](default_float=T.FLOAT64)
    except KeyError:
        raise ValueError(f"unknown target: {target!r} "
                         f"(targets: {', '.join(DIALECTS)})") from None


def _argument_types(kernel: Any, args: Sequence[Any], default_float: Any) -> Tuple[Any, ...]:
    """Types of the example arguments, otherwise of the first declared signature."""
    if args:
        return kernel.argument_types(args, default_float)
    if kernel.signatures:
        return kernel.signatures[0].args
    raise UnigpuError("translate(): give example arguments or declare a "
                      "signature in @jit(...)")
