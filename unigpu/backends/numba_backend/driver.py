"""Driver of a numba device: each operation is delegated to numba."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Iterator, Sequence

import numpy as np

from ...core.cache import WeakCompilationCache
from ...core.driver import Driver, KernelSpec
from ...core.launch import LaunchConfig
from ...core.memory import Buffer, DeviceArray
from ...core.streams import Event, Stream
from .limitations import NO_LIMITATIONS, Limitations
from .rebinding import rebinder_for

if TYPE_CHECKING:
    from .discovery import NumbaDevice


# Each operation runs in the context of its GPU (``with cuda.gpus[i]``): otherwise,
# numba would use the current context, that of GPU 0 by default.

class NumbaStream(Stream["NumbaDriver"]):
    """numba stream."""

    raw: Any

    def __init__(self, driver: NumbaDriver, raw: Any):
        super().__init__(driver)
        self.raw = raw

    def synchronize(self) -> None:
        with self.driver.activated():
            self.raw.synchronize()


class NumbaEvent(Event["NumbaDriver", NumbaStream]):
    """numba event."""

    raw: Any

    def __init__(self, driver: NumbaDriver, raw: Any, timing: bool):
        super().__init__(driver, timing)
        self.raw = raw

    def _record(self, stream: NumbaStream) -> None:
        with self.driver.activated():
            self.raw.record(stream.raw)

    def synchronize(self) -> None:
        with self.driver.activated():
            self.raw.synchronize()

    def query(self) -> bool:
        query = getattr(self.raw, "query", None)
        if query is None:
            return self.recorded
        with self.driver.activated():
            return bool(query())

    def wait(self, stream: Any = 0) -> None:
        with self.driver.activated():
            self.raw.wait(self.driver.resolve_stream(stream).raw)

    def _elapsed_ms(self, end: NumbaEvent) -> float:
        with self.driver.activated():
            return float(self.raw.elapsed_time(end.raw))


class NumbaBuffer(Buffer[NumbaStream]):
    """Buffer = numba array of bytes (``uint8``).

    :param activated: makes the GPU of the buffer current (:meth:`NumbaDriver.activated`).
    """

    raw: Any

    def __init__(self, raw: Any, activated: Callable[[], ContextManager[None]]):
        super().__init__(raw.size)
        self.raw = raw
        self._activated = activated

    def write(self, data: np.ndarray, stream: NumbaStream) -> None:
        with self._activated():
            self.raw[:data.size].copy_to_device(data, stream=stream.raw)

    def read(self, out: np.ndarray, stream: NumbaStream) -> None:
        with self._activated():
            self.raw[:out.size].copy_to_host(out, stream=stream.raw)

    def copy_from(self, other: NumbaBuffer, stream: NumbaStream) -> None:
        with self._activated():
            self.raw[:other.nbytes].copy_to_device(other.raw, stream=stream.raw)

    def typed(self, array: DeviceArray[Any, Any]) -> Any:
        """Typed numba view matching ``array``."""
        raw = self.raw if array.nbytes == self.nbytes else self.raw[:array.nbytes]
        return raw.view(array.dtype).reshape(array.shape)


class NumbaDriver(Driver[NumbaBuffer, NumbaStream, NumbaEvent]):
    """CUDA/HIP driver: each operation is delegated to numba."""

    def __init__(self, device: NumbaDevice, module: Any,
                 limitations: Limitations = NO_LIMITATIONS):
        super().__init__(device)
        self.module = module
        self._limitations = limitations
        self._rebinder = rebinder_for(module)
        self._kernels = WeakCompilationCache()
        with self.activated():
            self._default = NumbaStream(self, module.default_stream())

    @contextmanager
    def activated(self) -> Iterator[None]:
        """Make this driver's GPU current for numba (``with cuda.gpus[i]``)."""
        gpus = getattr(self.module, "gpus", None)
        if gpus is None:
            yield
            return
        with gpus[self.device.index]:
            yield

    def allocate(self, nbytes: int) -> NumbaBuffer:
        with self.activated():
            return NumbaBuffer(self.module.device_array(nbytes, dtype=np.uint8),
                               self.activated)

    @property
    def default_stream(self) -> NumbaStream:
        return self._default

    def create_stream(self) -> NumbaStream:
        with self.activated():
            return NumbaStream(self, self.module.stream())

    def create_event(self, timing: bool = True) -> NumbaEvent:
        with self.activated():
            try:
                raw = self.module.event(timing=timing)
            except TypeError:  # numba's simulator: event() without argument
                raw = self.module.event()
            return NumbaEvent(self, raw, timing)

    def synchronize(self) -> None:
        with self.activated():
            self.module.synchronize()

    def _dispatcher(self, kernel: KernelSpec) -> Any:
        return self._kernels.get_or_compile(kernel, "kernel", lambda: self._compile(kernel))

    def _compile(self, kernel: KernelSpec) -> Any:
        self._limitations.check(kernel)
        with self.activated():  # numba compiles for the architecture of the current GPU
            return self._rebinder.kernel(kernel)

    def launch(self, kernel: KernelSpec, config: LaunchConfig, args: Sequence[Any]) -> None:
        stream = self.resolve_stream(config.stream)
        dispatcher = self._dispatcher(kernel)
        values = [self._raw(a) for a in args]
        with self.activated():
            dispatcher[tuple(config.griddim), tuple(config.blockdim), stream.raw,
                       config.sharedmem](*values)

    def inspect(self, kernel: KernelSpec, args: Sequence[Any]) -> str:
        dispatcher = self._dispatcher(kernel)
        try:
            from numba import typeof
            signature = tuple(typeof(self._raw(a)) for a in args)
            with self.activated():
                dispatcher.compile(signature)
                assembly = dispatcher.inspect_asm(signature)
        except Exception as error:
            return f"(PTX code unavailable: {error})"
        return assembly if isinstance(assembly, str) else "\n".join(assembly.values())

    def _raw(self, arg: Any) -> Any:
        return self.own(arg).buffer.typed(arg) if isinstance(arg, DeviceArray) else arg
