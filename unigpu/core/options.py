"""Compilation options of ``@jit`` (same names as ``numba.cuda.jit``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Any, Dict, Mapping, Optional, Tuple


class JitOptions(ABC):
    """Options accepted by :func:`unigpu.jit`.

    They are passed as they are to numba on the CUDA and HIP backends. On
    the translated backends, only ``fastmath`` has an effect
    (``-cl-fast-relaxed-math`` in OpenCL, ``fastMathEnabled`` in Metal);
    the others are accepted so that the same code works everywhere.
    """

    debug: Optional[bool]
    opt: Optional[bool]
    lineinfo: bool
    fastmath: bool
    cache: bool
    inline: str
    forceinline: bool
    link: Tuple[Any, ...]
    max_registers: Optional[int]
    launch_bounds: Any
    lto: Optional[bool]
    shared_memory_carveout: Any

    @abstractmethod
    def changed(self) -> Dict[str, Any]:
        """Find the options to pass to numba.

        :return: value of each option that differs from its default one, by name.
        """


@dataclass(frozen=True)
class JitSettings(JitOptions):
    """Options given to one decorator."""

    debug: Optional[bool] = None
    opt: Optional[bool] = None
    lineinfo: bool = False
    fastmath: bool = False
    cache: bool = False
    inline: str = "never"
    forceinline: bool = False
    link: Tuple[Any, ...] = ()
    max_registers: Optional[int] = None
    launch_bounds: Any = None
    lto: Optional[bool] = None
    shared_memory_carveout: Any = None

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> JitSettings:
        """Build the options from the keyword arguments of ``@jit``.

        :param kwargs: option names and values.
        :return: the options, with their default value where none is given.
        :raises TypeError: for an unknown option.
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise TypeError(f"unknown jit option(s): {', '.join(unknown)} "
                            f"(possible options: {', '.join(sorted(known))})")
        values = dict(kwargs)
        if "link" in values:
            values["link"] = tuple(values["link"])
        return cls(**values)

    def changed(self) -> Dict[str, Any]:
        """Compare each field with that of settings built without any argument."""
        default = JitSettings()
        return {f.name: getattr(self, f.name) for f in fields(self)
                if getattr(self, f.name) != getattr(default, f.name)}
