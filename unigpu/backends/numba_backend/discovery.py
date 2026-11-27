"""Discovery of the numba devices: provider, platform, devices and their characteristics."""

from __future__ import annotations

from typing import Any, Callable, List

from ...core.device import Device, DeviceInfo, DeviceSpecs, DeviceType, Platform
from ...core.dims import Extent3
from ...core.provider import BackendUnavailableError, PlatformProvider
from .driver import NumbaDriver
from .imports import import_numba_cuda, import_numba_hip
from .limitations import HIP_LIMITATIONS, NO_LIMITATIONS, Limitations
from .simulator import is_cuda_simulator, patch_cuda_simulator


#: Default values of the characteristics that the driver does not expose.
DEFAULT_MAX_THREADS = 1024
DEFAULT_BLOCK_DIMS = (1024, 1024, 64)
DEFAULT_SHARED_MEMORY = 48 * 1024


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
    return DeviceSpecs(
        name=_text(attribute("name", f"GPU {attribute('id', 0)}")),
        vendor="NVIDIA" if backend == "cuda" else "AMD",
        device_type=DeviceType.GPU, compute_units=int(attribute("MULTIPROCESSOR_COUNT", 0)),
        max_threads_per_block=int(attribute("MAX_THREADS_PER_BLOCK", DEFAULT_MAX_THREADS)),
        max_block_dims=Extent3(*(int(d) for d in dims)),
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


def cuda_provider(loader: Callable[[], Any] = import_numba_cuda) -> NumbaProvider:
    """Provider of the NVIDIA CUDA platform."""
    return NumbaProvider("cuda", "NVIDIA CUDA (numba-cuda)", "NVIDIA CUDA", "NVIDIA", loader)


def hip_provider(loader: Callable[[], Any] = import_numba_hip) -> NumbaProvider:
    """Provider of the AMD ROCm (HIP) platform."""
    return NumbaProvider("hip", "AMD ROCm/HIP (numba-hip)", "AMD ROCm (HIP)", "AMD", loader,
                         limitations=HIP_LIMITATIONS)
