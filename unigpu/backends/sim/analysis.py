"""Static analysis of a kernel: does it contain barriers?"""

from __future__ import annotations

from typing import Any, Callable

from ...core.code import names_with_callees

#: Primitives that synchronize the threads of a block, or of a warp.
BARRIER_PRIMITIVES = frozenset({"syncthreads", "syncthreads_count", "syncthreads_and",
                                "syncthreads_or", "syncwarp"})


def uses_barrier(function: Callable[..., Any]) -> bool:
    """Tell whether a kernel, or a device function that it calls, uses a barrier.

    :param function: Python function of the kernel.
    :return: true if one of the names that they use is that of a barrier.
    """
    return bool(names_with_callees(function) & BARRIER_PRIMITIVES)
