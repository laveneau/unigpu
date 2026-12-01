"""The ``@jit`` decorator: kernels and device functions (same API as ``numba.cuda.jit``)."""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence, Tuple, Union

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
        """Find the types of the arguments: those of the first compatible declared signature,
        otherwise the inferred types (:func:`~unigpu.compiler.typeof.typeof`).

        :param args: arguments of the call.
        :param default_float: type given to the Python floats.
        :return: one type per argument.
        :raises TypeError: if no declared signature accepts these arguments.
        """

    @abstractmethod
    def __call__(self, *args: Any) -> Any:
        """Call the function from Python.

        :param args: arguments of the call.
        :return: result of the function, if it has one.
        """


class DeviceFunction(CompiledFunction):
    """Function callable from a kernel (``__device__`` in CUDA).

    Called from Python, it simply runs on the CPU (handy to test it).
    """

    __unigpu_device__ = True

    @abstractmethod
    def __call__(self, *args: Any) -> Any:
        """Run the Python function on the CPU.

        :param args: arguments of the function.
        :return: result of the Python function.
        """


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
        """Configure the kernel, like ``kernel[griddim, blockdim, stream, sharedmem]``.

        :param griddim: number of blocks, an integer or a tuple of 1 to 3 integers.
        :param blockdim: number of threads per block, an integer or a tuple of 1 to 3 integers.
        :param stream: stream of the launch (0: default stream).
        :param sharedmem: bytes of dynamic shared memory per block.
        :return: the kernel, ready to be called with its arguments.
        :raises LaunchError: if a size is invalid.
        """

    @abstractmethod
    def __getitem__(self, config: Any) -> ConfiguredKernel:
        """Configure the kernel with square brackets.

        :param config: ``griddim, blockdim(, stream(, sharedmem))``, as in :meth:`configure`.
        :return: the kernel, ready to be called with its arguments.
        :raises LaunchError: if the configuration is invalid.
        """

    @abstractmethod
    def forall(self, ntasks: int, tpb: int = 0, stream: Any = 0,
               sharedmem: int = 0) -> ForAll:
        """Configure a 1D launch covering a number of tasks.

        The kernel must check ``grid(1) < ntasks`` itself.

        :param ntasks: number of tasks, one per thread.
        :param tpb: threads per block (0: automatic choice).
        :param stream: stream of the launch (0: default stream).
        :param sharedmem: bytes of dynamic shared memory per block.
        :return: the launch, ready to be called with the arguments of the kernel.
        """

    @abstractmethod
    def __call__(self, *args: Any) -> None:
        """Refuse a call without configuration.

        :param args: arguments of the call, ignored.
        :raises LaunchError: always: a kernel is launched with a configuration.
        """

    @abstractmethod
    def inspect_code(self, *args: Any, device: Any = None) -> str:
        """Generate the code of the kernel without launching it.

        OpenCL C, Metal Shading Language, PTX (CUDA) or Python source (simulator).

        :param args: arguments that decide the types.
        :param device: device, or a value that designates it as in ``select_device()`` (the
            current device by default).
        :return: the generated code.
        """


class ConfiguredKernel(ABC):
    """Kernel bound to a launch configuration."""

    kernel: Kernel
    config: LaunchConfig

    @abstractmethod
    def __call__(self, *args: Any) -> None:
        """Launch the kernel on the current device.

        :param args: arguments of the kernel (device arrays, NumPy arrays or scalars).
        """


class ForAll(ABC):
    """Configuration computed at launch from the device's maximum block size."""

    @abstractmethod
    def __call__(self, *args: Any) -> None:
        """Launch the kernel on the current device.

        :param args: arguments of the kernel (device arrays, NumPy arrays or scalars).
        """


class DecoratedFunction(CompiledFunction):
    """Function given to ``@jit``, with its declared signatures.

    :param py_func: the Python function.
    :param options: options of the decorator.
    :param signatures: signature(s) declared to the decorator.
    """

    def __init__(self, py_func: Callable[..., Any], options: JitOptions,
                 signatures: SignatureLike = None):
        """Parse the signatures, and take the name and the documentation of the function."""
        self.py_func = py_func
        self.options = options
        self.raw_signatures = (
            () if signatures is None else
            (signatures,) if isinstance(signatures, str) else tuple(signatures))
        self.signatures = parse_signatures(self.raw_signatures)
        functools.update_wrapper(self, py_func)

    def argument_types(self, args: Sequence[Any], default_float: Any) -> Tuple[Any, ...]:
        """Compare the inferred types with the signatures, in the order of their declaration."""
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
        """Call the Python function directly."""
        return self.py_func(*args)

    def __repr__(self) -> str:
        """Show the name of the function.

        :return: text between angle brackets.
        """
        return f"<unigpu device function {self.py_func.__name__}>"


class JitKernel(DecoratedFunction, Kernel):
    """Kernel made by ``@jit``, launched on the device of the global session."""

    def configure(self, griddim: DimLike, blockdim: DimLike, stream: Any = 0,
                  sharedmem: int = 0) -> ConfiguredKernel:
        """Do the same as with square brackets."""
        return self[griddim, blockdim, stream, sharedmem]

    def __getitem__(self, config: Any) -> ConfiguredKernel:
        """Accept two to four values, and validate them immediately."""
        if not isinstance(config, tuple) or not 2 <= len(config) <= 4:
            raise LaunchError("syntax: kernel[griddim, blockdim(, stream(, sharedmem))](...)")
        griddim, blockdim, *launch = config
        return SessionLaunch(self, LaunchParameters.create((griddim, blockdim), *launch))

    def forall(self, ntasks: int, tpb: int = 0, stream: Any = 0,
               sharedmem: int = 0) -> ForAll:
        """Keep the values: the size of the blocks depends on the device of the launch."""
        return DeviceSizedLaunch(self, ntasks, (tpb, stream, sharedmem))

    def __call__(self, *args: Any) -> None:
        """Show in the error how to launch this kernel."""
        raise LaunchError(f"missing launch configuration: write "
                          f"{self.py_func.__name__}[griddim, blockdim](...)")

    def inspect_code(self, *args: Any, device: Any = None) -> str:
        """Ask the driver of the device, created on first use."""
        session = get_session()
        target = session.registry.find(device) if device is not None else None
        return session.driver(target).inspect(self, args)

    def __repr__(self) -> str:
        """Show the name of the function.

        :return: text between angle brackets.
        """
        return f"<unigpu kernel {self.py_func.__name__}>"


class SessionLaunch(ConfiguredKernel):
    """Configured kernel launched by the driver of the current device.

    :param kernel: kernel to launch.
    :param config: validated parameters of the launch.
    """

    def __init__(self, kernel: Kernel, config: LaunchConfig):
        """Keep the kernel and its configuration, whatever the current device."""
        self.kernel = kernel
        self.config = config

    def __call__(self, *args: Any) -> None:
        """Check the configuration and the types, then launch, between the copies of the NumPy
        arrays to the device and back."""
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
        """Separate the parameters of the launch."""
        self.kernel = kernel
        self.ntasks = ntasks
        self.tpb, self.stream, self.sharedmem = launch

    def __call__(self, *args: Any) -> None:
        """Size the blocks for the current device, then launch the configured kernel."""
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
    :return: the kernel or the device function, or a decorator that makes it if ``func_or_sig``
        is not a function.
    :raises TypeError: for an unknown option.
    """
    jit_options = JitSettings.from_kwargs(options)
    realization = JitDeviceFunction if device else JitKernel
    if callable(func_or_sig):
        return realization(func_or_sig, jit_options)
    signatures: SignatureLike = func_or_sig
    parse_signatures(signatures)  # immediate error if the signature is malformed
    return lambda function: realization(function, jit_options, signatures)
