"""Readable report on the detected platforms and devices (``detect()``)."""

from __future__ import annotations

from typing import List

from .._version import __version__
from .device import Device, Platform, format_bytes
from .registry import PlatformRegistry

__all__ = ["describe", "describe_device", "describe_platform", "format_bytes"]


def describe_device(device: Device, number: int) -> List[str]:
    """Lines describing a device."""
    info = device.info
    lines = [f"    [{number}] {info.name} — {info.device_type.label} ({device.key})"]
    details = [
        ("vendor", info.vendor),
        ("compute units", str(info.compute_units or "?")),
        ("threads per block (max)", str(info.max_threads_per_block)),
        ("block dimensions (max)", " x ".join(str(d) for d in info.max_block_dims)),
        ("shared memory per block", format_bytes(info.shared_memory_per_block)),
        ("global memory", format_bytes(info.global_memory)),
        ("float64", "yes" if info.supports_float64 else "no"),
    ]
    if info.max_allocation:
        details.append(("largest array", format_bytes(info.max_allocation)))
    if info.compute_capability:
        major, minor = info.compute_capability
        details.append(("compute capability", f"{major}.{minor}"))
    if info.driver_version:
        details.append(("driver", info.driver_version))
    lines.extend(f"          {label:27s}: {value}" for label, value in details)
    return lines


def describe_platform(platform: Platform) -> str:
    """Header line of a platform."""
    return (f"  Platform {platform.backend}:{platform.index} — {platform.name} "
            f"({platform.vendor}) {platform.version}")


def describe(registry: PlatformRegistry) -> str:
    """Complete report: platforms, devices and unavailable backends."""
    lines = [f"Detected platforms and devices (unigpu {__version__}):"]
    number = 0
    for platform in registry.get_platforms():
        lines.append(describe_platform(platform))
        for device in platform.get_devices():
            lines.extend(describe_device(device, number))
            number += 1
    missing = [p for p in registry.providers if not p.get_platforms()]
    if missing:
        lines.append("Unavailable backends:")
        lines.extend(f"  {p.backend:7s} {p.label}: {p.unavailable_reason or 'no device'}"
                     for p in missing)
    return "\n".join(lines)
