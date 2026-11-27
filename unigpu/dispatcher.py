"""The ``@jit`` decorator: kernels and device functions (same API as ``numba.cuda.jit``)."""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Sequence, Tuple, Union

from .compiler import types as T
from .compiler.signatures import Signature, parse_signatures
from .compiler.typeof import typeof
from .core.arguments import prepare_arguments
from .core.dims import DimLike
from .core.launch import LaunchConfig, LaunchParameters, forall_dims
from .core.options import JitOptions, JitSettings
from .core.session import get_session
from .errors import LaunchError

SignatureLike = Union[None, str, Sequence[str]]


class CompiledFunction(ABC):
    """What kernels and device functions share: Python function, options, signatures."""

    py_func: Callable[..., Any]
    options: JitOptions
    raw_signatures: Tuple[str, ...]
    signatures: Tuple[Signature, ...]

    @abstractmethod
    def argument_types(self, args: Sequence[Any], default_float: Any) -> Tuple[Any, ...]:
        """Argument types: those of the first compatible declared signature,
        otherwise the inferred types (:func:`~unigpu.compiler.typeof.typeof`).

        :raises TypeError: if no declared signature accepts these arguments.
        """


class DeviceFunction(CompiledFunction):
    """Function callable from a kernel (``__device__`` in CUDA).

    Called from Python, it simply runs on the CPU (handy to test it).
    """

    __unigpu_device__ = True

    @abstractmethod
    def __call__(self, *args: Any) -> Any:
        """Run the Python function on the CPU."""


class Kernel(CompiledFunction):
    """GPU kernel (``__global__`` in CUDA).

    Launched with a configuration, exactly as with numba-cuda ::

        kernel[griddim, blockdim](args)
        kernel[griddim, blockdim, stream](args)
        kernel[griddim, blockdim, stream, sharedmem](args)
        kernel.forall(ntasks)(args)
    """

    __unigpu_kernel__ = True

    @abstractmethod
    def configure(self, griddim: DimLike, blockdim: DimLike, stream: Any = 0,
                  sharedmem: int = 0) -> ConfiguredKernel:
        """Configured kernel, ready to be called."""

    @abstractmethod
    def __getitem__(self, config: Any) -> ConfiguredKernel:
        """Kernel configured by ``[griddim, blockdim(, stream(, sharedmem))]``."""

    @abstractmethod
    def forall(self, ntasks: int, tpb: int = 0, stream: Any = 0,
               sharedmem: int = 0) -> ForAll:
        """1D configuration covering ``ntasks`` tasks.

        The kernel must check ``grid(1) < ntasks`` itself.
        """

    @abstractmethod
    def __call__(self, *args: Any) -> None:
        """:raises LaunchError: a kernel is launched with a configuration."""

    @abstractmethod
    def inspect_code(self, *args: Any, device: Any = None) -> str:
        """Code generated for these arguments on the current device (or ``device``).

        OpenCL C, Metal Shading Language, PTX (CUDA) or Python source (simulator).
        """


class ConfiguredKernel(ABC):
    """Kernel bound to a launch configuration."""

    kernel: Kernel
    config: LaunchConfig

    @abstractmethod
    def __call__(self, *args: Any) -> None:
        """Launch the kernel on the current device."""


class ForAll(ABC):
    """Configuration computed at launch from the device's maximum block size."""

    @abstractmethod
    def __call__(self, *args: Any) -> None:
        """Launch the kernel on the current device."""


class DecoratedFunction(CompiledFunction):
    """Function given to ``@jit``, with its declared signatures.

    :param py_func: the Python function.
    :param options: options of the decorator.
    :param signatures: signature(s) declared to the decorator.
    """

    def __init__(self, py_func: Callable[..., Any], options: JitOptions,
                 signatures: SignatureLike = None):
        self.py_func = py_func
        self.options = options
        self.raw_signatures = (
            () if signatures is None else
            (signatures,) if isinstance(signatures, str) else tuple(signatures))
        self.signatures = parse_signatures(self.raw_signatures)
        functools.update_wrapper(self, py_func)

    def argument_types(self, args: Sequence[Any], default_float: Any) -> Tuple[Any, ...]:
        inferred = tuple(typeof(a, default_float) for a in args)
        if not self.signatures:
            return inferred
        for signature in self.signatures:
            if signature.accepts(inferred):
                return signature.args
        declared = ", ".join(str(s) for s in self.signatures)
        raise TypeError(f"{self.py_func.__name__}(): no declared signature ({declared}) "
                        f"accepts these arguments ({', '.join(str(t) for t in inferred)})")


class JitDeviceFunction(DecoratedFunction, DeviceFunction):
    """Device function made by ``@jit(device=True)``."""

    def __call__(self, *args: Any) -> Any:
        return self.py_func(*args)

    def __repr__(self) -> str:
        return f"<unigpu device function {self.py_func.__name__}>"


class JitKernel(DecoratedFunction, Kernel):
    """Kernel made by ``@jit``, launched on the device of the global session."""

    def configure(self, griddim: DimLike, blockdim: DimLike, stream: Any = 0,
                  sharedmem: int = 0) -> ConfiguredKernel:
        return self[griddim, blockdim, stream, sharedmem]

    def __getitem__(self, config: Any) -> ConfiguredKernel:
        if not isinstance(config, tuple) or not 2 <= len(config) <= 4:
            raise LaunchError("syntax: kernel[griddim, blockdim(, stream(, sharedmem))](...)")
        griddim, blockdim, *launch = config
        return SessionLaunch(self, LaunchParameters.create((griddim, blockdim), *launch))

    def forall(self, ntasks: int, tpb: int = 0, stream: Any = 0,
               sharedmem: int = 0) -> ForAll:
        return DeviceSizedLaunch(self, ntasks, (tpb, stream, sharedmem))

    def __call__(self, *args: Any) -> None:
        raise LaunchError(f"missing launch configuration: write "
                          f"{self.py_func.__name__}[griddim, blockdim](...)")

    def inspect_code(self, *args: Any, device: Any = None) -> str:
        session = get_session()
        target = session.registry.find(device) if device is not None else None
        return session.driver(target).inspect(self, args)

    def __repr__(self) -> str:
        return f"<unigpu kernel {self.py_func.__name__}>"


class SessionLaunch(ConfiguredKernel):
    """Configured kernel launched by the driver of the current device."""

    def __init__(self, kernel: Kernel, config: LaunchConfig):
        self.kernel = kernel
        self.config = config

    def __call__(self, *args: Any) -> None:
        driver = get_session().driver()
        self.config.check(driver.device.info)
        stream = driver.resolve_stream(self.config.stream)
        prepared = prepare_arguments(driver, args, stream)
        if self.kernel.signatures:  # same check on every backend
            self.kernel.argument_types(prepared.values, T.FLOAT64)
        driver.launch(self.kernel, self.config, prepared.values)
        prepared.finish(stream)


class DeviceSizedLaunch(ForAll):
    """1D launch whose blocks are sized, at launch, by the current device.

    :param kernel: the kernel.
    :param ntasks: number of tasks to cover.
    :param launch: threads per block (``0``: the device's maximum), stream and
        dynamic shared memory.
    """

    def __init__(self, kernel: Kernel, ntasks: int, launch: Tuple[int, Any, int]):
        self.kernel = kernel
        self.ntasks = ntasks
        self.tpb, self.stream, self.sharedmem = launch

    def __call__(self, *args: Any) -> None:
        limit = get_session().current_device().info.max_threads_per_block
        griddim, blockdim = forall_dims(self.ntasks, self.tpb, limit)
        self.kernel.configure(griddim, blockdim, self.stream, self.sharedmem)(*args)


def jit(func_or_sig: Union[Callable[..., Any], SignatureLike] = None, device: bool = False,
        **options: Any) -> Any:
    """Compile a Python function into a GPU kernel (or a device function).

    Used like ``numba.cuda.jit`` ::

        @unigpu.jit
        def kernel(a): ...

        @unigpu.jit("void(float32[:], float32)")
        def typed_kernel(a, x): ...

        @unigpu.jit(device=True)
        def square(x): return x * x

    :param func_or_sig: the function, or a (list of) type signature(s).
    :param device: ``True`` for a device function.
    :param options: compilation options (``fastmath``, ``debug``, ``lineinfo``...).
    :raises TypeError: for an unknown option.
    """
    jit_options = JitSettings.from_kwargs(options)

    def decorate(function: Callable[..., Any], signatures: SignatureLike = None):
        cls = JitDeviceFunction if device else JitKernel
        return cls(function, jit_options, signatures)

    if callable(func_or_sig):
        return decorate(func_or_sig)
    signatures: Optional[SignatureLike] = func_or_sig
    parse_signatures(signatures)  # immediate error if the signature is malformed
    return lambda function: decorate(function, signatures)
