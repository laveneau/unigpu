"""Streams (command queues) and events.

A **stream** (*stream* in CUDA, *command queue* in OpenCL and Metal) runs
its commands in order; two different streams can run in parallel.
**Events** mark a point of a stream and serve to synchronize or to time the
GPU.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional

from ..errors import UnigpuError

if TYPE_CHECKING:  # pragma: no cover
    from .driver import StreamManager

NANOSECONDS_PER_MILLISECOND = 1e6


class Stream(ABC):
    """Command queue of a device.

    :param driver: stream manager that created it.
    """

    driver: StreamManager

    def __init__(self, driver: StreamManager):
        self.driver = driver

    @abstractmethod
    def synchronize(self) -> None:
        """Wait until every command of the stream has completed."""

    @contextmanager
    def auto_synchronize(self) -> Iterator[Stream]:
        """Context manager that synchronizes the stream on exit (as numba does)."""
        try:
            yield self
        finally:
            self.synchronize()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} on {self.driver.device.key}>"


class Event(ABC):
    """Marker in a stream.

    :param driver: stream manager that created it.
    :param timing: is the event used to measure durations?
    """

    driver: StreamManager
    timing: bool
    #: has :meth:`record` been called?
    recorded: bool

    def __init__(self, driver: StreamManager, timing: bool = True):
        self.driver = driver
        self.timing = timing
        self.recorded = False

    def record(self, stream: Any = 0) -> None:
        """Place the event after the current commands of ``stream``."""
        self._record(self.driver.resolve_stream(stream))
        self.recorded = True

    def elapsed_time(self, end: Event) -> float:
        """Duration in milliseconds between this event and ``end`` (waits for ``end``).

        :raises UnigpuError: if the events are not recorded, cannot time, or
            do not belong to the same device.
        """
        if not (self.timing and end.timing):
            raise UnigpuError("events created with timing=False: no duration measurement")
        if not (self.recorded and end.recorded):
            raise UnigpuError("both events must be recorded (record())")
        if end.driver is not self.driver:
            raise UnigpuError("events of different devices")
        end.synchronize()
        return self._elapsed_ms(end)

    @abstractmethod
    def _record(self, stream: Stream) -> None:
        """Record the event in the stream."""

    @abstractmethod
    def synchronize(self) -> None:
        """Wait until the event is reached."""

    @abstractmethod
    def query(self) -> bool:
        """True if the event is reached (without waiting)."""

    @abstractmethod
    def wait(self, stream: Any = 0) -> None:
        """Make ``stream`` wait until the event is reached."""

    @abstractmethod
    def _elapsed_ms(self, end: Event) -> float:
        """Duration (ms) between two reached events."""


class TimestampEvent(Event):
    """Event whose instant is known as a timestamp in nanoseconds."""

    @abstractmethod
    def timestamp_ns(self) -> int:
        """Timestamp of the event (ns), once reached."""

    def _elapsed_ms(self, end: Event) -> float:
        return (end.timestamp_ns() - self.timestamp_ns()) / NANOSECONDS_PER_MILLISECOND


class HostTimestampEvent(TimestampEvent):
    """Event timestamped by the host after synchronizing the stream.

    Used when the driver gives no GPU timestamp (simulator, Metal):
    :meth:`record` waits for the stream's commands, then reads the clock.
    """

    def __init__(self, driver: StreamManager, timing: bool = True):
        super().__init__(driver, timing)
        self._timestamp: Optional[int] = None

    def _record(self, stream: Stream) -> None:
        stream.synchronize()
        self._timestamp = time.perf_counter_ns()

    def synchronize(self) -> None:
        """Nothing to wait for: the event is reached as soon as it is recorded."""

    def query(self) -> bool:
        return self.recorded

    def wait(self, stream: Any = 0) -> None:
        """Nothing to wait for: the event is reached as soon as it is recorded."""

    def timestamp_ns(self) -> int:
        if self._timestamp is None:
            raise UnigpuError("event not recorded")
        return self._timestamp


def event_elapsed_time(start: Event, end: Event) -> float:
    """Duration in milliseconds between two events (``cuda.event_elapsed_time``)."""
    return start.elapsed_time(end)
