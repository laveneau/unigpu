"""One thread of the cooperative execution: a generator that stops at each barrier."""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from collections.abc import Hashable
from types import ModuleType
from typing import Any, Generator, Iterator, Optional, Protocol, Tuple, Union

import numpy as np

from ...core.dims import Dim3
from ...lang.deferred import DeferredConversions
from ...lang.runtime import activated
from .barrier_requests import LOOP, BarrierRequest
from .checked import CheckedArray
from .diagnostics import annotate, describe_thread
from .pace import PACE_PREFIX, Turns
from .runtime import ThreadRuntime
from .thread_progress import ThreadProgress

#: A rewritten kernel, which gives its requests and receives the replies.
KernelGenerator = Generator[BarrierRequest, Union[int, Turns, None], Any]

#: Types whose equal values are identical, once their type is compared.
_EXACT_TYPES = (bool, int, str, type(None))

#: Objects that never change for a thread (the memory knows the changes of the arrays).
_CONSTANT_TYPES = (CheckedArray, Dim3, DeferredConversions, ModuleType)


class CooperativeThread(ABC):
    """Thread of a block, which runs from one stop to the next."""

    runtime: ThreadRuntime
    #: Where the thread waits; ``None`` if it has not started, or has ended.
    request: Optional[BarrierRequest]
    #: Can the thread run?
    ready: bool

    @property
    @abstractmethod
    def stuck(self) -> bool:
        """Is it proved that only a change of the memory can make the thread progress?"""

    @abstractmethod
    def resume(self, reply: Optional[int] = None) -> None:
        """Let the thread leave its stop, with the ``reply`` of its barrier."""

    @abstractmethod
    def run(self) -> None:
        """Run up to the next barrier, to a loop that only another thread can end, or to the
        end of the kernel."""

    @abstractmethod
    def state(self) -> Hashable:
        """What the thread does next depends only on this state, on the memory and on the
        replies of the barriers. A state that cannot be compared is equal to no other."""


class ThreadFactory(Protocol):
    """Makes a thread of a block (:class:`GeneratorThread`)."""

    def __call__(self, runtime: ThreadRuntime, generator: KernelGenerator,
                 progress: ThreadProgress) -> CooperativeThread:
        """Thread that runs ``generator`` in ``runtime``."""


class GeneratorThread(CooperativeThread):
    """Thread that runs the generator version of a kernel.

    :param runtime: primitives of the thread.
    :param generator: kernel called with its arguments.
    :param progress: tells when the thread turns in a loop without any progress.
    """

    def __init__(self, runtime: ThreadRuntime, generator: KernelGenerator,
                 progress: ThreadProgress):
        self.runtime = runtime
        self.request = None
        self.ready = True
        self._generator = generator
        self._progress = progress
        self._reply: Optional[int] = None

    @property
    def stuck(self) -> bool:
        return self._progress.stuck

    def resume(self, reply: Optional[int] = None) -> None:
        self._reply, self.ready = reply, True

    def run(self) -> None:
        self.ready = False
        with activated(self.runtime):
            self._advance()
            while self._progresses_in_a_loop():
                self._advance()

    def _advance(self) -> None:
        """Run up to the next stop."""
        self.request = self._next_request(self._answer())

    def _answer(self) -> Union[int, Turns, None]:
        """What the thread gets when it leaves its stop, if it has started."""
        if self.request is None:
            return None
        if self.request.kind == LOOP:
            return self._progress.next_turns(self.request.line)
        self._progress.leave_barrier()
        return self._reply

    def _progresses_in_a_loop(self) -> bool:
        return (self.request is not None and self.request.kind == LOOP
                and not self._progress.stalled(self.request.line, self.state))

    def _next_request(self, reply: Union[int, Turns, None]) -> Optional[BarrierRequest]:
        try:
            return self._generator.send(reply)
        except StopIteration:
            return None
        except Exception as error:
            annotate(error, describe_thread(self.runtime))
            raise

    def state(self) -> Hashable:
        contribution = self.request.contribution if self.request else None
        return contribution, tuple(
            (called.gi_code, called.gi_frame.f_lasti,
             tuple((name, _comparable(value))
                   for name, value in called.gi_frame.f_locals.items()
                   if not name.startswith(PACE_PREFIX)))
            for called in _call_stack(self._generator))


def _call_stack(generator: Any) -> Iterator[Any]:
    """``generator``, the device function where it has stopped, the one that this calls..."""
    while generator is not None:
        yield generator
        generator = generator.gi_yieldfrom


class _SameObject(Hashable):
    """Object equal to itself only, kept so that no other one takes its identity."""

    def __init__(self, value: Any):
        self._value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SameObject) and other._value is self._value

    def __hash__(self) -> int:
        return id(self._value)


def _comparable(value: Any) -> Hashable:
    """Equal for two identical values only (0.0 and -0.0 are different, 1 and 1.0 too), and
    for none if the value may change without being replaced (a list...)."""
    kind = type(value)
    if kind in _EXACT_TYPES:
        return kind, value
    if kind is tuple:
        return kind, tuple(map(_comparable, value))
    if isinstance(value, _CONSTANT_TYPES):
        return _SameObject(value)
    return _encoded(value) or object()


def _encoded(value: Any) -> Optional[Tuple[type, Hashable]]:
    """Type and exact content of a number or of a range; ``None`` for another value."""
    if type(value) is float:
        return float, struct.pack("d", value)
    if isinstance(value, (np.number, np.bool_)):
        return type(value), value.tobytes()
    return (range, repr(value)) if type(value) is range else None
