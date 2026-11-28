"""How a target language gives the position of a thread, and synchronizes the threads."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ...lang.runtime import Geometry
from .names import SYNC_COUNT_HELPER, SYNC_COUNTER

_AXES = "xyz"


class ThreadSyntax(ABC):
    """Position of the thread (``threadIdx``, ``grid``...) and barriers of a GPU language."""

    @abstractmethod
    def geometry(self, kind: Geometry, axis: int) -> str:
        """C expression (``int``) of a component of ``threadIdx``, ``blockIdx``..."""

    def global_index(self, axis: int) -> str:
        """Global index ``blockIdx * blockDim + threadIdx`` along an axis."""
        terms = (self.geometry(kind, axis)
                 for kind in (Geometry.BLOCK_IDX, Geometry.BLOCK_DIM, Geometry.THREAD_IDX))
        return "({} * {} + {})".format(*terms)

    def global_size(self, axis: int) -> str:
        """Global size ``gridDim * blockDim`` along an axis."""
        g = self.geometry(Geometry.GRID_DIM, axis)
        b = self.geometry(Geometry.BLOCK_DIM, axis)
        return f"({g} * {b})"

    def linear_thread_index(self) -> str:
        """Linear index of the thread within its block (0 ... block size - 1)."""
        t = [self.geometry(Geometry.THREAD_IDX, k) for k in range(3)]
        d = [self.geometry(Geometry.BLOCK_DIM, k) for k in range(3)]
        return f"(({t[2]} * {d[1]} + {t[1]}) * {d[0]} + {t[0]})"

    def block_size(self) -> str:
        """Number of threads of the block."""
        d = [self.geometry(Geometry.BLOCK_DIM, k) for k in range(3)]
        return f"({d[0]} * {d[1]} * {d[2]})"

    @staticmethod
    def axis_name(axis: int) -> str:
        """Name ``x``, ``y`` or ``z`` of an axis."""
        return _AXES[axis]

    def geometry_parameters(self) -> List[str]:
        """Implicit kernel parameters giving the position of the thread."""
        return []

    def device_geometry_parameters(self) -> List[str]:
        """Hidden device function parameters giving the position of the thread."""
        return []

    def device_geometry_arguments(self) -> List[str]:
        """Arguments matching :meth:`device_geometry_parameters`."""
        return []

    # -- synchronization ------------------------------------------------------------
    @abstractmethod
    def barrier(self) -> str:
        """C call of the block barrier (without semicolon)."""

    @abstractmethod
    def sync_counter_declaration(self) -> str:
        """Declaration (kernel scope) of the hidden counter of ``syncthreads_count``."""

    @abstractmethod
    def syncthreads_count_helper(self) -> str:
        """Code of the helper function :data:`SYNC_COUNT_HELPER`."""

    def syncthreads_count_call(self, predicate: str) -> str:
        """Call of :data:`SYNC_COUNT_HELPER`."""
        return (f"{SYNC_COUNT_HELPER}(&{SYNC_COUNTER}, {predicate}, "
                f"{self.linear_thread_index()})")
