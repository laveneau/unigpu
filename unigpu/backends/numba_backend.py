"""CUDA (numba-cuda) and ROCm/HIP (numba-hip) backends.

No translator here: the API of unigpu kernels *is* that of ``numba.cuda``.
:class:`KernelRebinder` recreates the Python function of the kernel,
replacing the ``unigpu`` module by ``numba.cuda`` (or ``numba.hip``) in its
global variables, then hands it to numba's compiler. Since numba-hip
reproduces numba-cuda's API, both backends share all the code of this
module; only the numba module differs (dependency injection).
"""

from __future__ import annotations

import ast
import copy
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (Any, Callable, ContextManager, Dict, Iterator, List, Mapping, Optional,
                    Sequence, Set)

import numpy as np

from .. import lang
from ..compiler.source import FunctionSource
from ..core.cache import WeakCompilationCache
from ..core.code import code_names, loaded_names, names_with_callees, referenced
from ..core.device import Device, DeviceInfo, DeviceType, Platform
from ..core.dims import Dim3
from ..core.driver import Driver, KernelSpec
from ..core.launch import LaunchConfig
from ..core.memory import Buffer, DeviceArray
from ..core.provider import BackendUnavailableError, PlatformProvider
from ..core.streams import Event, Stream
from ..errors import CompilationError, UnigpuError

#: Default values of the characteristics that the driver does not expose.
DEFAULT_MAX_THREADS = 1024
DEFAULT_BLOCK_DIMS = (1024, 1024, 64)
DEFAULT_SHARED_MEMORY = 48 * 1024

#: Modules whose contents are replaced by ``numba.cuda`` in kernels.
_UNIGPU_MODULES = frozenset({"unigpu", "unigpu.lang", "unigpu.lang.stubs"})

#: Primitives that numba only knows as attributes of its module (``cuda.threadIdx``,
#: ``cuda.shared``...), by the identity of the unigpu object.
_MODULE_ATTRIBUTES = {
    id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
    if isinstance(getattr(lang, name), (lang.GeometryStub, lang.Namespace))}

#: Name, in a rewritten kernel, of the numba module (``numba.cuda`` or ``numba.hip``).
NUMBA_MODULE_NAME = "_ug_numba"


@dataclass(frozen=True)
class Limitations:
    """Features of the kernel language that a numba package does not provide.

    :param library: name of the package, for the messages.
    :param features: name revealing the feature in a kernel → description.
    :param advice: what to do instead.
    """

    library: str = ""
    features: Mapping[str, str] = field(default_factory=dict)
    advice: str = ""
    #: description of dynamic shared memory, if the package does not provide it
    dynamic_shared: str = ""

    def check(self, kernel: KernelSpec) -> None:
        """:raises CompilationError: if ``kernel`` (or a device function) uses one of them."""
        used = names_with_callees(kernel.py_func)
        missing = [text for name, text in self.features.items() if name in used]
        if self.dynamic_shared and uses_dynamic_shared(kernel.py_func):
            missing.append(self.dynamic_shared)
        if missing:
            raise CompilationError(f"{kernel.py_func.__name__}(): {self.library} does not "
                                   f"support {', '.join(missing)}. {self.advice}")


#: numba-cuda provides the whole kernel language.
NO_LIMITATIONS = Limitations()

#: Limitations listed by numba-hip itself (README, "Numba HIP: Limitations").
HIP_LIMITATIONS = Limitations(
    library="numba-hip",
    features={"atomic": "atomic operations on arrays (gpu.atomic...)",
              "print": "print() in a kernel", "float16": "float16 (half precision)"},
    dynamic_shared="dynamic shared memory (shared.array(0, ...))",
    advice="On an AMD GPU, the OpenCL backend (ROCm's OpenCL) supports them: "
           "gpu.select_device(\"opencl\").")


def uses_dynamic_shared(function: Callable[..., Any], seen: Optional[Set[int]] = None) -> bool:
    """True if ``function``, or a device function it calls, declares dynamic shared
    memory (``shared.array(0, dtype)``). A function without source code counts as not."""
    seen = set() if seen is None else seen
    if id(function) in seen:
        return False
    seen.add(id(function))
    try:
        source = FunctionSource(function)
    except UnigpuError:
        pass
    else:
        if any(_is_dynamic_shared(node, source) for node in ast.walk(source.tree)):
            return True
    names = code_names(function) | set(function.__code__.co_freevars)
    callees = (referenced(function, name) for name in names)
    return any(uses_dynamic_shared(callee.py_func, seen) for callee in callees
               if getattr(callee, "__unigpu_device__", False))


def _is_dynamic_shared(node: ast.AST, source: FunctionSource) -> bool:
    """``node`` is ``shared.array(0, ...)`` (or ``gpu.shared.array(shape=0, ...)``)."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "array" and _value(node.func.value, source) is lang.shared):
        return False
    shape = node.args[0] if node.args else next(
        (keyword.value for keyword in node.keywords if keyword.arg == "shape"), None)
    return isinstance(shape, ast.Constant) and shape.value == 0


def _value(node: ast.AST, source: FunctionSource) -> Any:
    """Value of a global name or of an attribute of one (``gpu.shared``), else ``None``."""
    if isinstance(node, ast.Name):
        value = source.lookup(node.id)
        return None if source.is_missing(value) else value
    if isinstance(node, ast.Attribute):
        base = _value(node.value, source)
        return None if base is None else getattr(base, node.attr, None)
    return None


def import_numba_cuda():
    """Import ``numba.cuda`` (NVIDIA's numba-cuda package).

    :raises BackendUnavailableError: if numba-cuda or the CUDA libraries are missing.
    """
    try:
        from numba import cuda
    except ImportError:
        raise BackendUnavailableError("numba-cuda is not installed "
                                      "(pip install \"numba-cuda[cu12]\")") from None
    except Exception as error:
        raise BackendUnavailableError(f"CUDA unusable: {_explain(error)}") from None
    return cuda


def import_numba_hip():
    """Import ``numba.hip`` (AMD's numba-hip package).

    :raises BackendUnavailableError: if numba-hip or ROCm are missing.
    """
    try:
        from numba import hip
    except ImportError:
        raise BackendUnavailableError("numba-hip is not installed (pip install numba-hip, "
                                      "on a machine where ROCm is installed)") from None
    except Exception as error:
        raise BackendUnavailableError(f"ROCm unusable: {_explain(error)}") from None
    return hip


#: Removed NumPy functions that numba-cuda 0.30 still depends on.
_REMOVED_NUMPY_FUNCTIONS = ("row_stack",)


def _explain(error: Exception) -> str:
    """Import error message, with the solution for the known incompatibilities."""
    message = str(error)
    if isinstance(error, AttributeError) and any(f in message for f in _REMOVED_NUMPY_FUNCTIONS):
        return (f"{message} — numba-cuda is not compatible with this NumPy version: "
                "install \"numpy<2.5\"")
    return message


def is_cuda_simulator(module: Any) -> bool:
    """True if ``module`` is numba's simulator (``NUMBA_ENABLE_CUDASIM=1``)."""
    return hasattr(module, "FakeCUDAKernel")


class SimulatorScalarType:
    """Scalar type usable by numba's simulator.

    It converts to a NumPy dtype (``dtype`` attribute) and stays callable like
    ``np.float32`` (``gpu.float32(x)``).
    """

    def __init__(self, np_type: Any):
        self._np_type = np_type
        self.dtype = np.dtype(np_type)
        self.itemsize = self.dtype.itemsize

    def __call__(self, *args: Any) -> Any:
        return self._np_type(*args)

    def __repr__(self) -> str:
        return f"<simulation type {self.dtype}>"


class SimulatorPrimitive:
    """Primitive imported on its own (``from unigpu import grid``), for the simulator.

    numba's simulator only creates ``threadIdx``, ``grid``... while a kernel
    runs, in a fake module: this proxy fetches them there at call time.
    """

    def __init__(self, name: str):
        self._name = name

    def _target(self) -> Any:
        from numba.cuda.simulator.kernel import _get_kernel_context
        return getattr(_get_kernel_context(), self._name)

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self._target(), attribute)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._target()(*args, **kwargs)


def _simulator_objects() -> Dict[int, Any]:
    objects = {id(getattr(lang, name)): SimulatorPrimitive(name) for name in lang.PRIMITIVE_NAMES}
    objects.update({id(getattr(lang, name)): SimulatorScalarType(getattr(lang, name))
                    for name in lang.DTYPE_NAMES})
    return objects


def add_missing_types(module: Any) -> None:
    """Give ``module`` the scalar types of numba that it does not export.

    A kernel writes ``gpu.float16`` like ``gpu.float32``, which becomes
    ``cuda.float16``: numba-cuda however exports ``float32`` but not ``float16``.
    """
    try:
        from numba import types as numba_types
    except ImportError:  # fake module of the tests
        return
    for name in lang.DTYPE_NAMES:
        if not hasattr(module, name) and hasattr(numba_types, name):
            setattr(module, name, getattr(numba_types, name))


def patch_cuda_simulator(module: Any) -> None:
    """Add the types (``cuda.float32``...) to the fake module of numba's simulator.

    The simulator does not expose them, and its dynamic shared memory requires
    a type with ``itemsize``: :class:`SimulatorScalarType` satisfies both.
    """
    from numba.cuda.simulator import kernelapi

    for name in lang.DTYPE_NAMES:
        if not isinstance(getattr(kernelapi.FakeCUDAModule, name, None), SimulatorScalarType):
            setattr(kernelapi.FakeCUDAModule, name, SimulatorScalarType(getattr(lang, name)))


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def device_info(module: Any, raw: Any, backend: str) -> DeviceInfo:
    """Characteristics of a numba device (missing attributes → default values)."""
    def attribute(name: str, default: Any) -> Any:
        try:
            return getattr(raw, name)
        except Exception:  # unknown to the binding (AttributeError) or refused by the driver
            return default

    dims = tuple(attribute(f"MAX_BLOCK_DIM_{axis}", default)
                 for axis, default in zip("XYZ", DEFAULT_BLOCK_DIMS))
    capability = attribute("compute_capability", None)
    return DeviceInfo(
        name=_text(attribute("name", f"GPU {attribute('id', 0)}")),
        vendor="NVIDIA" if backend == "cuda" else "AMD",
        device_type=DeviceType.GPU, compute_units=int(attribute("MULTIPROCESSOR_COUNT", 0)),
        max_threads_per_block=int(attribute("MAX_THREADS_PER_BLOCK", DEFAULT_MAX_THREADS)),
        max_block_dims=Dim3(*(int(d) for d in dims)),
        shared_memory_per_block=int(attribute("MAX_SHARED_MEMORY_PER_BLOCK",
                                              DEFAULT_SHARED_MEMORY)),
        global_memory=_total_memory(module, raw), supports_float64=True,
        compute_capability=tuple(capability) if capability else None)


def _total_memory(module: Any, raw: Any) -> int:
    """Total memory of the GPU (0 if the driver does not give it)."""
    try:
        if hasattr(raw, "get_memory_info"):
            return int(raw.get_memory_info()[1])
        with module.gpus[raw.id]:
            return int(module.current_context().get_memory_info()[1])
    except Exception:
        return 0


class NumbaDevice(Device["NumbaPlatform"]):
    """GPU driven by numba."""

    def __init__(self, platform_: NumbaPlatform, index: int, raw: Any):
        super().__init__(platform_, index, device_info(platform_.module, raw, platform_.backend))
        self.raw = raw

    def create_driver(self) -> NumbaDriver:
        return NumbaDriver(self, self.platform.module, self.platform.limitations)


class NumbaPlatform(Platform):
    """CUDA or ROCm platform."""

    def __init__(self, backend: str, name: str, vendor: str, module: Any,
                 limitations: Limitations = NO_LIMITATIONS):
        super().__init__(backend, 0, name, vendor, _runtime_version(module))
        self.module = module
        self.limitations = limitations

    def _discover_devices(self) -> List[NumbaDevice]:
        return [NumbaDevice(self, i, d) for i, d in enumerate(self.module.list_devices())]


def _runtime_version(module: Any) -> str:
    try:
        return ".".join(str(v) for v in module.runtime.get_version())
    except Exception:
        return "simulator" if is_cuda_simulator(module) else "?"


class NumbaProvider(PlatformProvider):
    """Provider of the numba platforms (CUDA or HIP).

    :param loader: function importing the numba module (``numba.cuda`` or ``numba.hip``).
    :param limitations: features that this numba package does not provide.
    """

    def __init__(self, backend: str, label: str, platform_name: str, vendor: str,
                 loader: Callable[[], Any], *, limitations: Limitations = NO_LIMITATIONS):
        super().__init__()
        self.backend, self.label = backend, label
        self._platform_name, self._vendor = platform_name, vendor
        self._loader = loader
        self._limitations = limitations

    def _discover_platforms(self) -> List[NumbaPlatform]:
        module = self._loader()
        if not module.is_available():
            raise BackendUnavailableError("no GPU detected by the driver")
        if is_cuda_simulator(module):
            patch_cuda_simulator(module)
        return [NumbaPlatform(self.backend, self._platform_name, self._vendor, module,
                              self._limitations)]


class KernelRebinder:
    """Prepare a unigpu function for numba's compiler.

    :param module: ``numba.cuda`` or ``numba.hip``.
    """

    def __init__(self, module: Any):
        self._module = module
        # numba's simulator runs Python: the primitives work there even on their own
        self._rewrites_namespaces = not is_cuda_simulator(module)
        if is_cuda_simulator(module):
            self._objects = _simulator_objects()
            self._attributes_only: Dict[int, str] = {}
        else:
            add_missing_types(module)
            self._objects = {id(getattr(lang, name)): getattr(module, name)
                             for name in lang.PRIMITIVE_NAMES if hasattr(module, name)}
            # numba types its stubs (classes: cuda.syncthreads, hip.shared...) as
            # attributes of its module; numba-hip, unlike numba-cuda, not on their own
            self._attributes_only = {
                id(getattr(lang, name)): name for name in lang.PRIMITIVE_NAMES
                if id(getattr(lang, name)) in _MODULE_ATTRIBUTES
                or isinstance(getattr(module, name, None), type)}
        self._device_functions = WeakCompilationCache()
        self._in_progress: Set[int] = set()

    def kernel(self, kernel: KernelSpec) -> Any:
        """numba dispatcher of the kernel."""
        decorator = self._module.jit(*self._signatures(kernel), **kernel.options.changed())
        return decorator(self.rebind(kernel.py_func))

    def device_function(self, function: Any) -> Any:
        """numba device function (compiled once per function)."""
        if id(function) in self._in_progress:
            raise UnigpuError(f"recursion between device functions ({function.py_func.__name__})")
        self._in_progress.add(id(function))
        try:
            return self._device_functions.get_or_compile(function, "device", lambda: (
                self._module.jit(*self._signatures(function), device=True,
                                 **function.options.changed())(self.rebind(function.py_func))))
        finally:
            self._in_progress.discard(id(function))

    @staticmethod
    def _signatures(function: Any) -> List[Any]:
        raw = list(function.raw_signatures)
        return [raw] if len(raw) > 1 else raw

    def rebind(self, py_func: Callable[..., Any]) -> Callable[..., Any]:
        """Copy of ``py_func`` whose globals in use point to numba."""
        namespaces = self._namespaces_on_their_own(py_func)
        if namespaces:
            return _with_metadata(self._rewrite(py_func, namespaces), py_func)
        environment = dict(py_func.__globals__)
        for name in code_names(py_func) & environment.keys():
            environment[name] = self.replacement(environment[name])
        closure = None
        if py_func.__closure__:
            closure = tuple(types.CellType(self.replacement(cell.cell_contents))
                            for cell in py_func.__closure__)
        rebound = types.FunctionType(py_func.__code__, environment, py_func.__name__,
                                     py_func.__defaults__, closure)
        return _with_metadata(rebound, py_func)

    def _namespaces_on_their_own(self, py_func: Callable[..., Any]) -> Dict[str, str]:
        """Names read by ``py_func`` that designate ``threadIdx``, ``shared``,
        ``syncthreads``... imported on their own (``from unigpu import shared``), which
        numba only types as attributes of its module: ``{name: primitive}``."""
        if not self._rewrites_namespaces:
            return {}
        found = {}
        for name in loaded_names(py_func):
            value = referenced(py_func, name)
            primitive = self._attributes_only.get(id(value))
            if primitive is not None and value is getattr(lang, primitive):
                found[name] = primitive
        return found

    def _rewrite(self, py_func: Callable[..., Any], namespaces: Dict[str, str]
                 ) -> Callable[..., Any]:
        """Version of ``py_func`` where ``shared.array`` becomes ``cuda.shared.array``...

        numba only types these primitives as attributes of its module: on
        their own, it refuses them (``Untyped global name 'shared'``).
        """
        try:
            source = FunctionSource(py_func)
        except UnigpuError as error:
            names = ", ".join(sorted(namespaces.values()))
            raise UnigpuError(
                f"{error}. numba needs it to rewrite {names}, imported on their own; "
                f"otherwise, write gpu.{min(namespaces.values())} (with import unigpu as gpu)"
            ) from None
        namespace = dict(source.environment)
        for name in (code_names(py_func) | set(py_func.__code__.co_freevars)) & \
                namespace.keys():
            namespace[name] = self.replacement(namespace[name])
        namespace[NUMBA_MODULE_NAME] = self._module
        tree = NamespaceRewriter(namespaces).visit(copy.deepcopy(source.tree))
        return source.rebuild(tree, namespace)

    def replacement(self, value: Any) -> Any:
        """numba equivalent of an object referenced by a kernel."""
        if isinstance(value, types.ModuleType) and value.__name__ in _UNIGPU_MODULES:
            return self._module
        if getattr(value, "__unigpu_device__", False):
            return self.device_function(value)
        return self._objects.get(id(value), value)


class NamespaceRewriter(ast.NodeTransformer):
    """``threadIdx.x`` → ``_ug_numba.threadIdx.x`` (``_ug_numba``: ``numba.cuda``).

    :param names: name in the kernel → name of the primitive (``{"sh": "shared"}``).
    """

    def __init__(self, names: Dict[str, str]):
        self._names = names

    def visit_Name(self, node: ast.Name) -> ast.AST:
        primitive = self._names.get(node.id)
        if primitive is None or not isinstance(node.ctx, ast.Load):
            return node
        module = ast.Name(NUMBA_MODULE_NAME, ast.Load())
        return ast.copy_location(ast.Attribute(module, primitive, ast.Load()), node)


def _with_metadata(rebound: Callable[..., Any], py_func: Callable[..., Any]
                   ) -> Callable[..., Any]:
    rebound.__qualname__ = py_func.__qualname__
    rebound.__module__ = py_func.__module__
    rebound.__doc__ = py_func.__doc__
    return rebound




# Each operation runs in the context of its GPU (``with cuda.gpus[i]``): otherwise,
# numba would use the current context, that of GPU 0 by default.

class NumbaStream(Stream["NumbaDriver"]):
    """numba stream."""

    def __init__(self, driver: NumbaDriver, raw: Any):
        super().__init__(driver)
        self.raw = raw

    def synchronize(self) -> None:
        with self.driver.activated():
            self.raw.synchronize()


class NumbaEvent(Event["NumbaDriver", NumbaStream]):
    """numba event."""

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
        self._rebinder = KernelRebinder(module)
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


def cuda_provider(loader: Callable[[], Any] = import_numba_cuda) -> NumbaProvider:
    """Provider of the NVIDIA CUDA platform."""
    return NumbaProvider("cuda", "NVIDIA CUDA (numba-cuda)", "NVIDIA CUDA", "NVIDIA", loader)


def hip_provider(loader: Callable[[], Any] = import_numba_hip) -> NumbaProvider:
    """Provider of the AMD ROCm (HIP) platform."""
    return NumbaProvider("hip", "AMD ROCm/HIP (numba-hip)", "AMD ROCm (HIP)", "AMD", loader,
                         limitations=HIP_LIMITATIONS)
