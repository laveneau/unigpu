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
        """Write a component of ``threadIdx``, ``blockIdx``...

        :param kind: the primitive.
        :param axis: 0, 1 or 2, for x, y or z.
        :return: C expression (``int``).
        """

    def global_index(self, axis: int) -> str:
        """Write the global index ``blockIdx * blockDim + threadIdx`` along an axis.

        :param axis: 0, 1 or 2, for x, y or z.
        :return: C expression (``int``).
        """
        terms = (self.geometry(kind, axis)
                 for kind in (Geometry.BLOCK_IDX, Geometry.BLOCK_DIM, Geometry.THREAD_IDX))
        return "({} * {} + {})".format(*terms)

    def global_size(self, axis: int) -> str:
        """Write the global size ``gridDim * blockDim`` along an axis.

        :param axis: 0, 1 or 2, for x, y or z.
        :return: C expression (``int``).
        """
        g = self.geometry(Geometry.GRID_DIM, axis)
        b = self.geometry(Geometry.BLOCK_DIM, axis)
        return f"({g} * {b})"

    def linear_thread_index(self) -> str:
        """Write the linear index of the thread within its block (0 ... block size - 1).

        :return: C expression (``int``).
        """
        t = [self.geometry(Geometry.THREAD_IDX, k) for k in range(3)]
        d = [self.geometry(Geometry.BLOCK_DIM, k) for k in range(3)]
        return f"(({t[2]} * {d[1]} + {t[1]}) * {d[0]} + {t[0]})"

    def block_size(self) -> str:
        """Write the number of threads of the block.

        :return: C expression (``int``).
        """
        d = [self.geometry(Geometry.BLOCK_DIM, k) for k in range(3)]
        return f"({d[0]} * {d[1]} * {d[2]})"

    @staticmethod
    def axis_name(axis: int) -> str:
        """Name an axis.

        :param axis: 0, 1 or 2.
        :return: ``x``, ``y`` or ``z``.
        """
        return _AXES[axis]

    def geometry_parameters(self) -> List[str]:
        """Declare the implicit kernel parameters giving the position of the thread.

        :return: declarations; none by default.
        """
        return []

    def device_geometry_parameters(self) -> List[str]:
        """Declare the hidden device function parameters giving the position of the thread.

        :return: declarations; none by default.
        """
        return []

    def device_geometry_arguments(self) -> List[str]:
        """Write the arguments matching :meth:`device_geometry_parameters`.

        :return: C expressions; none by default.
        """
        return []

    # -- synchronization ------------------------------------------------------------
    @abstractmethod
    def barrier(self) -> str:
        """Write the block barrier.

        :return: C call (without semicolon).
        """

    @abstractmethod
    def sync_counter_declaration(self) -> str:
        """Declare the hidden counter of ``syncthreads_count`` (kernel scope).

        :return: the declaration, with its semicolon.
        """

    @abstractmethod
    def syncthreads_count_helper(self) -> str:
        """Write the helper function :data:`SYNC_COUNT_HELPER`.

        :return: its code; it gives the number of threads whose predicate is true.
        """

    def syncthreads_count_call(self, predicate: str) -> str:
        """Write the call of :data:`SYNC_COUNT_HELPER`.

        :param predicate: C condition.
        :return: the call, with the counter and the index of the thread.
        """
        return (f"{SYNC_COUNT_HELPER}(&{SYNC_COUNTER}, {predicate}, "
                f"{self.linear_thread_index()})")
