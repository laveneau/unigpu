"""Platforms and devices (OpenCL's discovery model).

As in OpenCL, the hardware is described on two levels:

* a **platform** is the implementation (driver) of a vendor:
  "NVIDIA CUDA", "Portable Computing Language", "Apple Metal"...;
* each platform exposes **devices** (GPUs, CPUs, accelerators).

A device knows how to create its **driver** (:class:`~unigpu.core.driver.Driver`),
the equivalent of an OpenCL or CUDA context.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, List, Optional, Sequence, Tuple

from ..errors import DeviceMemoryError
from .dims import Dim3
from .families import PlatformT

if TYPE_CHECKING:  # pragma: no cover
    from .driver import Driver

_UNITS = ("B", "KiB", "MiB", "GiB", "TiB")


def format_bytes(nbytes: int) -> str:
    """Format a memory size to be read.

    :param nbytes: size in bytes.
    :return: for example ``"3.4 GiB"``, or ``"?"`` if the size is unknown (zero or less).
    """
    if nbytes <= 0:
        return "?"
    value, unit = float(nbytes), 0
    while value >= 1024 and unit < len(_UNITS) - 1:
        value /= 1024
        unit += 1
    return f"{value:.0f} {_UNITS[unit]}" if unit == 0 else f"{value:.1f} {_UNITS[unit]}"


class DeviceType(enum.Flag):
    """Device type (can be combined: ``DeviceType.GPU | DeviceType.CPU``)."""

    CPU = enum.auto()
    GPU = enum.auto()
    ACCELERATOR = enum.auto()
    SIMULATOR = enum.auto()
    ALL = CPU | GPU | ACCELERATOR | SIMULATOR

    @property
    def label(self) -> str:
        """Readable name of the type."""
        return self.name or "?"


class DeviceInfo(ABC):
    """Characteristics of a device (equivalent of ``clGetDeviceInfo``).

    Memory sizes are in bytes; zero means "unknown".
    """

    name: str
    vendor: str
    device_type: DeviceType
    compute_units: int
    max_threads_per_block: int
    max_block_dims: Dim3
    shared_memory_per_block: int
    global_memory: int
    supports_float64: bool
    driver_version: str
    compute_capability: Optional[Tuple[int, int]]
    max_allocation: int


@dataclass(frozen=True)
class DeviceSpecs(DeviceInfo):
    """Characteristics as the driver reports them."""

    name: str
    vendor: str
    device_type: DeviceType
    compute_units: int
    max_threads_per_block: int
    max_block_dims: Dim3
    shared_memory_per_block: int
    global_memory: int
    supports_float64: bool
    driver_version: str = ""
    compute_capability: Optional[Tuple[int, int]] = None
    #: Largest buffer that the driver allocates (OpenCL, Metal); 0: no known limit.
    max_allocation: int = 0


class Platform(ABC):
    """A vendor's implementation, grouping devices.

    :param backend: backend name (``"opencl"``, ``"cuda"``...).
    :param index: rank of the platform within its backend.
    :param description: name, vendor and version of the platform.
    """

    #: backend name.
    backend: str
    #: rank of the platform within its backend.
    index: int
    #: name of the platform.
    name: str
    #: vendor of the platform.
    vendor: str
    #: version of the platform.
    version: str

    def __init__(self, backend: str, index: int, description: Tuple[str, str, str]):
        """Describe the platform; its devices are only discovered when they are asked for."""
        self.backend = backend
        self.index = index
        self.name, self.vendor, self.version = description
        self._devices: Optional[List[Device[Any]]] = None

    def get_devices(self, device_type: DeviceType = DeviceType.ALL) -> List[Device[Any]]:
        """List the devices of the platform (like ``clGetDeviceIDs``), discovered once.

        :param device_type: types to keep.
        :return: devices of these types, in the order of the driver.
        """
        if self._devices is None:
            self._devices = list(self._discover_devices())
        return [d for d in self._devices if d.device_type & device_type]

    @abstractmethod
    def _discover_devices(self) -> Sequence[Device[Any]]:
        """Ask the driver for the list of devices.

        :return: every device of the platform, whatever its type.
        """

    def __repr__(self) -> str:
        """Show the identifier, the name and the version of the platform.

        :return: text between angle brackets.
        """
        return f"<Platform {self.backend}:{self.index} {self.name!r} ({self.version})>"


class Device(ABC, Generic[PlatformT]):
    """Compute device (``with gpus[1]:`` makes it current: :class:`DeviceScope`).

    :param platform: platform of the device.
    :param index: rank of the device on its platform.
    :param info: characteristics of the device.
    """

    #: platform of the device.
    platform: PlatformT
    #: rank of the device on its platform.
    index: int
    #: characteristics of the device.
    info: DeviceInfo

    def __init__(self, platform: PlatformT, index: int, info: DeviceInfo):
        """Describe the device; its driver is only created by :meth:`create_driver`."""
        self.platform = platform
        self.index = index
        self.info = info

    @property
    def id(self) -> int:
        """Rank of the device within its platform (numba's ``device.id``)."""
        return self.index

    @property
    def name(self) -> str:
        """Name of the device, given by its driver."""
        return self.info.name

    @property
    def device_type(self) -> DeviceType:
        """Type of the device."""
        return self.info.device_type

    @property
    def backend(self) -> str:
        """Name of the backend of the platform."""
        return self.platform.backend

    @property
    def key(self) -> str:
        """Identifier ``backend:platform:device`` (e.g. ``"opencl:0:1"``)."""
        return f"{self.backend}:{self.platform.index}:{self.index}"

    @abstractmethod
    def create_driver(self) -> Driver[Any, Any, Any]:
        """Create the driver (execution context) of this device.

        :return: a new driver at each call (the session keeps one per device).
        """

    def check_allocation(self, nbytes: int) -> None:
        """Check that the driver accepts buffers of a given size.

        OpenCL drivers often limit a buffer to a quarter of the memory of the GPU
        (``CL_DEVICE_MAX_MEM_ALLOC_SIZE``), Metal to ``maxBufferLength``.

        :param nbytes: size of the buffer, in bytes.
        :raises DeviceMemoryError: if the driver refuses buffers of this size.
        """
        limit = self.info.max_allocation
        if limit and nbytes > limit:
            raise DeviceMemoryError(
                f"cannot allocate {format_bytes(nbytes)} on {self.name}: its driver allows "
                f"at most {format_bytes(limit)} per array")

    def __repr__(self) -> str:
        """Show the identifier, the name and the type of the device.

        :return: text between angle brackets.
        """
        return f"<Device {self.key} {self.name!r} ({self.device_type.label})>"
