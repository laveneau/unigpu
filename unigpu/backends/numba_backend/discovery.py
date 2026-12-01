"""Discovery of the numba devices: provider, platform, devices and their characteristics."""

from __future__ import annotations

import functools
from abc import ABC
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from ...core.device import Device, DeviceInfo, DeviceSpecs, DeviceType, Platform
from ...core.dims import Extent3
from ...core.provider import BackendUnavailableError, PlatformProvider
from .driver import NumbaDriver
from .imports import import_numba_cuda, import_numba_hip
from .limitations import (CUDA_SIMULATOR_LIMITATIONS, HIP_LIMITATIONS, NO_LIMITATIONS,
                          Limitations)
from .simulator import is_cuda_simulator, patch_cuda_simulator


#: Default values of the characteristics that the driver does not expose.
DEFAULT_MAX_THREADS = 1024
DEFAULT_BLOCK_DIMS = (1024, 1024, 64)
DEFAULT_SHARED_MEMORY = 48 * 1024


def _text(value: Any) -> str:
    """Read a text that some bindings give as bytes.

    :param value: the text, as ``str`` or ``bytes``.
    :return: the same text, as ``str``.
    """
    return value.decode() if isinstance(value, bytes) else str(value)


def device_info(module: Any, raw: Any, vendor: str) -> DeviceInfo:
    """Read the characteristics of a device; default values replace those that are missing.

    :param module: the numba module.
    :param raw: device given by numba.
    :param vendor: vendor of the device.
    :return: its characteristics.
    """
    read = functools.partial(_attribute, raw)
    return DeviceSpecs(
        name=_text(read("name", f"GPU {read('id', 0)}")), vendor=vendor,
        device_type=DeviceType.GPU, compute_units=int(read("MULTIPROCESSOR_COUNT", 0)),
        max_threads_per_block=int(read("MAX_THREADS_PER_BLOCK", DEFAULT_MAX_THREADS)),
        max_block_dims=_block_dims(read),
        shared_memory_per_block=int(read("MAX_SHARED_MEMORY_PER_BLOCK", DEFAULT_SHARED_MEMORY)),
        global_memory=_total_memory(module, raw), supports_float64=True,
        compute_capability=_compute_capability(read))


def _attribute(raw: Any, name: str, default: Any) -> Any:
    """Read an attribute of a device.

    :param raw: device given by numba.
    :param name: name of the attribute.
    :param default: value used instead of a missing one.
    :return: the value, ``default`` if the binding cannot give it.
    """
    try:
        return getattr(raw, name)
    except Exception:  # unknown to the binding (AttributeError) or refused by the driver
        return default


def _block_dims(read: Callable[[str, Any], Any]) -> Extent3:
    """Read the maximum dimensions of a block.

    :param read: gives the value of an attribute of the device, or the default one.
    :return: maximum number of threads along each axis.
    """
    return Extent3(*(int(read(f"MAX_BLOCK_DIM_{axis}", default))
                     for axis, default in zip("XYZ", DEFAULT_BLOCK_DIMS)))


def _compute_capability(read: Callable[[str, Any], Any]) -> Optional[Tuple[int, int]]:
    """Read the compute capability.

    :param read: gives the value of an attribute of the device, or the default one.
    :return: major and minor numbers, ``None`` if the device has none.
    """
    capability = read("compute_capability", None)
    return (int(capability[0]), int(capability[1])) if capability else None


def _total_memory(module: Any, raw: Any) -> int:
    """Read the total memory of a GPU, from the device or otherwise from its context.

    :param module: the numba module.
    :param raw: device given by numba.
    :return: size in bytes, 0 if the driver does not give it.
    """
    try:
        if hasattr(raw, "get_memory_info"):
            return int(raw.get_memory_info()[1])
        with module.gpus[raw.id]:
            return int(module.current_context().get_memory_info()[1])
    except Exception:
        return 0


class NumbaDevice(Device["NumbaPlatform"]):
    """GPU driven by numba.

    :param platform_: platform of the GPU.
    :param index: rank of the GPU on its platform.
    :param raw: device given by numba.
    """

    def __init__(self, platform_: NumbaPlatform, index: int, raw: Any):
        """Read the characteristics of the GPU."""
        super().__init__(platform_, index, device_info(platform_.module, raw, platform_.vendor))
        self.raw = raw

    def create_driver(self) -> NumbaDriver:
        """Create a driver with the limitations of the platform."""
        return NumbaDriver(self, self.platform.module, self.platform.limitations)


class NumbaPackage(ABC):
    """A numba package that reaches GPUs (numba-cuda, numba-hip)."""

    backend: str
    label: str
    platform_name: str
    vendor: str
    limitations: Limitations
    simulator_limitations: Limitations


@dataclass(frozen=True)
class PackageDescription(NumbaPackage):
    """What unigpu knows of a numba package.

    :param limitations: what it does not provide on a GPU.
    :param simulator_limitations: what it does not provide if numba's simulator replaces it.
    """

    backend: str
    label: str
    platform_name: str
    vendor: str
    limitations: Limitations = NO_LIMITATIONS
    simulator_limitations: Limitations = NO_LIMITATIONS


#: numba-cuda, for the NVIDIA GPUs.
CUDA_PACKAGE = PackageDescription("cuda", "NVIDIA CUDA (numba-cuda)", "NVIDIA CUDA", "NVIDIA",
                                  simulator_limitations=CUDA_SIMULATOR_LIMITATIONS)

#: numba-hip, for the AMD GPUs.
HIP_PACKAGE = PackageDescription("hip", "AMD ROCm/HIP (numba-hip)", "AMD ROCm (HIP)", "AMD",
                                 HIP_LIMITATIONS, HIP_LIMITATIONS)


class NumbaPlatform(Platform):
    """CUDA or ROCm platform.

    :param package: the numba package.
    :param module: its module (``numba.cuda``, ``numba.hip``).
    """

    module: Any
    limitations: Limitations

    def __init__(self, package: NumbaPackage, module: Any):
        """Choose the limitations, those of the package or of numba's simulator."""
        super().__init__(package.backend, 0, (package.platform_name, package.vendor,
                                              _runtime_version(module)))
        self.module = module
        self.limitations = (package.simulator_limitations if is_cuda_simulator(module)
                            else package.limitations)

    def _discover_devices(self) -> List[NumbaDevice]:
        """Ask numba for the devices."""
        return [NumbaDevice(self, i, d) for i, d in enumerate(self.module.list_devices())]


def _runtime_version(module: Any) -> str:
    """Read the version of the CUDA or HIP runtime.

    :param module: the numba module.
    :return: for example ``"12.4"``, ``"simulator"`` for numba's simulator, or ``"?"`` if the
        version cannot be read.
    """
    try:
        return ".".join(str(v) for v in module.runtime.get_version())
    except Exception:
        return "simulator" if is_cuda_simulator(module) else "?"


class NumbaProvider(PlatformProvider):
    """Provider of the numba platforms (CUDA or HIP).

    :param package: the numba package.
    :param loader: function importing its module (``numba.cuda`` or ``numba.hip``).
    """

    def __init__(self, package: NumbaPackage, loader: Callable[[], Any]):
        """Keep the loader, called at the discovery."""
        super().__init__()
        self.backend, self.label = package.backend, package.label
        self._package = package
        self._loader = loader

    def _discover_platforms(self) -> List[NumbaPlatform]:
        """Import the numba package, which gives one platform; numba's simulator is completed first.
        """
        module = self._loader()
        if not module.is_available():
            raise BackendUnavailableError("no GPU detected by the driver")
        if is_cuda_simulator(module):
            patch_cuda_simulator(module)
        return [NumbaPlatform(self._package, module)]


def cuda_provider(loader: Callable[[], Any] = import_numba_cuda) -> NumbaProvider:
    """Create the provider of the NVIDIA CUDA platform.

    :param loader: function importing ``numba.cuda``.
    :return: the provider, which imports nothing yet.
    """
    return NumbaProvider(CUDA_PACKAGE, loader)


def hip_provider(loader: Callable[[], Any] = import_numba_hip) -> NumbaProvider:
    """Create the provider of the AMD ROCm (HIP) platform.

    :param loader: function importing ``numba.hip``.
    :return: the provider, which imports nothing yet.
    """
    return NumbaProvider(HIP_PACKAGE, loader)
