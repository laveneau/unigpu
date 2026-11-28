"""Contract of the events: what the streams, the timings and the benchmarks may expect of
every backend (Liskov substitution), checked on each realization. The drivers, their streams
and the libraries of the backends are replaced by fakes whose clock advances by one
millisecond at each reading."""

from contextlib import nullcontext
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from unigpu.backends.numba_backend.driver import NumbaEvent
from unigpu.backends.opencl import OpenCLEvent
from unigpu.core.streams import Event, HostTimestampEvent
from unigpu.errors import UnigpuError

from unit.mocks import realizes

COMPLETE = "complete"


class EventContract:
    """What every event guarantees; a realization creates its events on a driver."""

    realization: type

    def driver(self):
        raise NotImplementedError

    def event(self, driver=None, timing=True):
        raise NotImplementedError

    def recorded(self, driver):
        event = self.event(driver)
        event.record()
        return event

    def test_it_is_an_event(self):
        assert realizes(self.realization, Event)
        assert isinstance(self.event(), self.realization)

    def test_a_new_event_is_not_reached(self):
        event = self.event()
        assert not event.recorded and not event.query()

    def test_a_recorded_event_is_reached_once_synchronized(self):
        event = self.recorded(self.driver())
        event.synchronize()
        assert event.recorded and event.query()

    def test_an_event_is_recorded_on_the_default_stream_unless_told(self):
        driver = self.driver()
        self.event(driver).record()
        self.event(driver).record("stream")
        assert [c.args for c in driver.resolve_stream.call_args_list] == [(0,), ("stream",)]

    def test_the_time_between_two_recorded_events_is_measured(self):
        driver = self.driver()
        start = self.recorded(driver)
        elapsed = start.elapsed_time(self.recorded(driver))
        assert isinstance(elapsed, float) and elapsed >= 0

    def test_both_events_must_be_recorded(self):
        driver = self.driver()
        with pytest.raises(UnigpuError, match="recorded"):
            self.recorded(driver).elapsed_time(self.event(driver))

    def test_events_without_timing_measure_nothing(self):
        driver = self.driver()
        start, end = self.event(driver, timing=False), self.event(driver)
        start.record()
        end.record()
        with pytest.raises(UnigpuError, match="timing=False"):
            start.elapsed_time(end)

    def test_events_of_different_devices_measure_nothing(self):
        with pytest.raises(UnigpuError, match="different devices"):
            self.recorded(self.driver()).elapsed_time(self.recorded(self.driver()))


class TestHostTimestampEvent(EventContract):
    realization = HostTimestampEvent

    def driver(self):
        return SimpleNamespace(resolve_stream=Mock(return_value=SimpleNamespace(
            synchronize=Mock())))

    def event(self, driver=None, timing=True):
        return HostTimestampEvent(driver or self.driver(), timing)


class Marker:
    """Timestamp command of an OpenCL queue, completed when waited for."""

    def __init__(self, clock):
        self.profile = SimpleNamespace(end=next(clock))
        self.command_execution_status = "queued"

    def wait(self):
        self.command_execution_status = COMPLETE


class TestOpenCLEvent(EventContract):
    realization = OpenCLEvent

    def driver(self):
        clock = count(0, 1_000_000)
        return SimpleNamespace(
            resolve_stream=Mock(return_value=SimpleNamespace(queue="queue")),
            enqueue_timestamp=lambda queue: Marker(clock),
            cl=SimpleNamespace(command_execution_status=SimpleNamespace(COMPLETE=COMPLETE),
                               enqueue_barrier=Mock()))

    def event(self, driver=None, timing=True):
        return OpenCLEvent(driver or self.driver(), timing)


class NumbaRawEvent:
    """Event of numba: its instant is that of its recording."""

    def __init__(self, clock):
        self.clock, self.instant = clock, None

    def record(self, stream):
        self.instant = next(self.clock)

    def synchronize(self):
        """Reached as soon as recorded."""

    def query(self):
        return self.instant is not None

    def wait(self, stream):
        """Nothing to wait for."""

    def elapsed_time(self, end):
        return end.instant - self.instant


class TestNumbaEvent(EventContract):
    realization = NumbaEvent

    def driver(self):
        return SimpleNamespace(resolve_stream=Mock(return_value=SimpleNamespace(raw="stream")),
                               activated=nullcontext, clock=count(0, 1.0))

    def event(self, driver=None, timing=True):
        driver = driver or self.driver()
        return NumbaEvent(driver, NumbaRawEvent(driver.clock), timing)
