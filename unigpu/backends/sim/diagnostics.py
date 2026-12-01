"""Error messages of the simulator: which thread failed?"""

from __future__ import annotations

from ...lang.runtime import Geometry
from .runtime import ThreadRuntime


def annotate(error: BaseException, note: str) -> None:
    """Add a note to an exception (``add_note`` only exists from Python 3.11).

    :param error: exception to complete.
    :param note: text shown after its message.
    """
    if hasattr(error, "add_note"):
        error.add_note(note)
    else:  # Python < 3.11
        error.__notes__ = [*getattr(error, "__notes__", []), note]


def describe_thread(runtime: ThreadRuntime) -> str:
    """Designate a thread in an error message.

    :param runtime: primitives of the thread.
    :return: ``"(in thread threadIdx=(...), blockIdx=(...))"``.
    """
    tid = tuple(runtime.geometry(Geometry.THREAD_IDX))
    bid = tuple(runtime.geometry(Geometry.BLOCK_IDX))
    return f"(in thread threadIdx={tid}, blockIdx={bid})"
