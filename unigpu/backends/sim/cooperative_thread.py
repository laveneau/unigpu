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
        """Let the thread leave its stop; it only runs at the next :meth:`run`.

        :param reply: reply of its barrier, if it has one.
        """

    @abstractmethod
    def run(self) -> None:
        """Run up to the next barrier, to a loop that only another thread can end, or to the
        end of the kernel."""

    @abstractmethod
    def state(self) -> Hashable:
        """Describe where the thread is. What it does next depends only on this state, on the memory
        and on the replies of the barriers.

        :return: the state; one that cannot be compared is equal to no other.
        """


class ThreadFactory(Protocol):
    """Makes a thread of a block (:class:`GeneratorThread`)."""

    def __call__(self, runtime: ThreadRuntime, generator: KernelGenerator,
                 progress: ThreadProgress) -> CooperativeThread:
        """Make a thread, ready to start.

        :param runtime: primitives of the thread.
        :param generator: kernel called with its arguments.
        :param progress: tells when the thread turns in a loop without any progress.
        :return: the thread.
        """


class GeneratorThread(CooperativeThread):
    """Thread that runs the generator version of a kernel.

    :param runtime: primitives of the thread.
    :param generator: kernel called with its arguments.
    :param progress: tells when the thread turns in a loop without any progress.
    """

    def __init__(self, runtime: ThreadRuntime, generator: KernelGenerator,
                 progress: ThreadProgress):
        """Prepare the thread: the kernel starts at the first :meth:`run`."""
        self.runtime = runtime
        self.request = None
        self.ready = True
        self._generator = generator
        self._progress = progress
        self._reply: Optional[int] = None

    @property
    def stuck(self) -> bool:
        """Proved by the progress of the thread."""
        return self._progress.stuck

    def resume(self, reply: Optional[int] = None) -> None:
        """Keep the reply, which the generator receives when the thread runs."""
        self._reply, self.ready = reply, True

    def run(self) -> None:
        """Activate the primitives once, then cross the stops of the loops where the thread
        progresses."""
        self.ready = False
        with activated(self.runtime):
            self._advance()
            while self._progresses_in_a_loop():
                self._advance()

    def _advance(self) -> None:
        """Run up to the next stop."""
        self.request = self._next_request(self._answer())

    def _answer(self) -> Union[int, Turns, None]:
        """Choose what the generator receives when the thread leaves its stop.

        :return: the next turns in a loop, the reply of a barrier, or ``None`` at the start.
        """
        if self.request is None:
            return None
        if self.request.kind == LOOP:
            return self._progress.next_turns(self.request.line)
        self._progress.leave_barrier()
        return self._reply

    def _progresses_in_a_loop(self) -> bool:
        """Tell whether the thread can leave its stop without the others.

        :return: true in a loop, unless its state has already been seen.
        """
        return (self.request is not None and self.request.kind == LOOP
                and not self._progress.stalled(self.request.line, self.state))

    def _next_request(self, reply: Union[int, Turns, None]) -> Optional[BarrierRequest]:
        """Run the generator up to its next stop. An error receives a note that designates the
        thread.

        :param reply: what the generator receives.
        :return: its request, or ``None`` at the end of the kernel.
        """
        try:
            return self._generator.send(reply)
        except StopIteration:
            return None
        except Exception as error:
            annotate(error, describe_thread(self.runtime))
            raise

    def state(self) -> Hashable:
        """Give the contribution to the barrier, then the code, the position and the variables of
        the kernel and of the device functions where it has stopped."""
        contribution = self.request.contribution if self.request else None
        return contribution, tuple(
            (called.gi_code, called.gi_frame.f_lasti,
             tuple((name, _comparable(value))
                   for name, value in called.gi_frame.f_locals.items()
                   if not name.startswith(PACE_PREFIX)))
            for called in _call_stack(self._generator))


def _call_stack(generator: Any) -> Iterator[Any]:
    """Follow the calls of a stopped generator.

    :param generator: generator of the kernel.
    :return: this one, the device function where it has stopped, the one that this calls...
    """
    while generator is not None:
        yield generator
        generator = generator.gi_yieldfrom


class _SameObject(Hashable):
    """Object equal to itself only, kept so that no other one takes its identity.

    :param value: the object.
    """

    def __init__(self, value: Any):
        """Keep the object alive."""
        self._value = value

    def __eq__(self, other: object) -> bool:
        """Compare the identities.

        :param other: any value.
        :return: true if it holds the same object.
        """
        return isinstance(other, _SameObject) and other._value is self._value

    def __hash__(self) -> int:
        """Use the identity, as :meth:`__eq__` does.

        :return: identity of the object.
        """
        return id(self._value)


def _comparable(value: Any) -> Hashable:
    """Convert a value so that only identical ones are equal: 0.0 and -0.0 are different, 1 and 1.0
    too. A value that may change without being replaced (a list...) is equal to no other.

    :param value: value of a variable.
    :return: what to compare in its place.
    """
    kind = type(value)
    if kind in _EXACT_TYPES:
        return kind, value
    if kind is tuple:
        return kind, tuple(map(_comparable, value))
    if isinstance(value, _CONSTANT_TYPES):
        return _SameObject(value)
    return _encoded(value) or object()


def _encoded(value: Any) -> Optional[Tuple[type, Hashable]]:
    """Encode a number or a range with its type and its exact content.

    :param value: value of a variable.
    :return: the type and the content, ``None`` for another value.
    """
    if type(value) is float:
        return float, struct.pack("d", value)
    if isinstance(value, (np.number, np.bool_)):
        return type(value), value.tobytes()
    return (range, repr(value)) if type(value) is range else None
