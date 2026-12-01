"""Readable report on the detected platforms and devices (``detect()``)."""

from __future__ import annotations

import itertools
from typing import List, Tuple

from .._version import __version__
from .device import Device, DeviceInfo, Platform, format_bytes
from .registry import PlatformRegistry

__all__ = ["describe", "describe_device", "describe_platform", "format_bytes"]


def describe_device(device: Device, number: int) -> List[str]:
    """Describe a device.

    :param device: device to describe.
    :param number: rank of the device, as :meth:`PlatformRegistry.find` expects it.
    :return: lines of text: the device, then its characteristics.
    """
    info = device.info
    details = _characteristics(info) + _optional_characteristics(info)
    return [f"    [{number}] {info.name} — {info.device_type.label} ({device.key})",
            *(f"          {label:27s}: {value}" for label, value in details)]


def _characteristics(info: DeviceInfo) -> List[Tuple[str, str]]:
    """List what every device tells.

    :param info: characteristics of the device.
    :return: labels and formatted values.
    """
    return [
        ("vendor", info.vendor),
        ("compute units", str(info.compute_units or "?")),
        ("threads per block (max)", str(info.max_threads_per_block)),
        ("block dimensions (max)", " x ".join(str(d) for d in info.max_block_dims)),
        ("shared memory per block", format_bytes(info.shared_memory_per_block)),
        ("global memory", format_bytes(info.global_memory)),
        ("float64", "yes" if info.supports_float64 else "no"),
    ]


def _optional_characteristics(info: DeviceInfo) -> List[Tuple[str, str]]:
    """List what only some drivers tell.

    :param info: characteristics of the device.
    :return: labels and formatted values of what is known.
    """
    details = []
    if info.max_allocation:
        details.append(("largest array", format_bytes(info.max_allocation)))
    if info.compute_capability:
        major, minor = info.compute_capability
        details.append(("compute capability", f"{major}.{minor}"))
    if info.driver_version:
        details.append(("driver", info.driver_version))
    return details


def describe_platform(platform: Platform) -> str:
    """Describe a platform, without its devices.

    :param platform: platform to describe.
    :return: a line of text.
    """
    return (f"  Platform {platform.backend}:{platform.index} — {platform.name} "
            f"({platform.vendor}) {platform.version}")


def describe(registry: PlatformRegistry) -> str:
    """Write the complete report: platforms, devices and unavailable backends.

    :param registry: platforms to describe.
    :return: text to print.
    """
    return "\n".join([f"Detected platforms and devices (unigpu {__version__}):",
                      *_platform_lines(registry), *_unavailable_lines(registry)])


def _platform_lines(registry: PlatformRegistry) -> List[str]:
    """Describe each platform, with its devices numbered across the platforms.

    :param registry: platforms to describe.
    :return: lines of text.
    """
    lines = []
    numbers = itertools.count()
    for platform in registry.get_platforms():
        lines.append(describe_platform(platform))
        for device in platform.get_devices():
            lines.extend(describe_device(device, next(numbers)))
    return lines


def _unavailable_lines(registry: PlatformRegistry) -> List[str]:
    """Describe the backends without a platform, and why they have none.

    :param registry: platforms to describe.
    :return: lines of text, none if every backend has a platform.
    """
    missing = [p for p in registry.providers if not p.get_platforms()]
    if not missing:
        return []
    return ["Unavailable backends:",
            *(f"  {p.backend:7s} {p.label}: {p.unavailable_reason or 'no device'}"
              for p in missing)]
