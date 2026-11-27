"""Unit tests of the streams and events: their stream manager and the streams are mocks."""

import pytest

from unigpu.core import streams
from unigpu.core.device import Device
from unigpu.core.driver import StreamManager
from unigpu.core.streams import (Event, HostTimestampEvent, Stream, TimestampEvent,
                                 event_elapsed_time)
from unigpu.errors import UnigpuError

from ..mocks import mock_of, realization_of


@pytest.fixture
def stream():
    return mock_of(Stream)


@pytest.fixture
def manager(stream):
    manager = mock_of(StreamManager, device=mock_of(Device, key="fake:0:0"))
    manager.resolve_stream.return_value = stream
    return manager


class TestStream:
    def test_belongs_to_its_manager(self, manager):
        s = realization_of(Stream, manager)
        assert s.driver is manager
        assert repr(s) == "<MockedStream on fake:0:0>"

    def test_auto_synchronize_synchronizes_on_exit(self, manager):
        s = realization_of(Stream, manager)
        with s.auto_synchronize() as inside:
            assert inside is s
            s.synchronize.assert_not_called()
        s.synchronize.assert_called_once_with()

    def test_auto_synchronize_synchronizes_after_an_error(self, manager):
        s = realization_of(Stream, manager)
        with pytest.raises(KeyError), s.auto_synchronize():
            raise KeyError
        s.synchronize.assert_called_once_with()


def recorded(event):
    event.record()
    return event


class TestEvent:
    def test_is_recorded_in_the_stream_of_its_manager(self, manager, stream):
        event = realization_of(Event, manager)
        assert not event.recorded and event.timing
        event.record("mine")
        manager.resolve_stream.assert_called_once_with("mine")
        event._record.assert_called_once_with(stream)
        assert event.recorded

    def test_elapsed_time_waits_for_the_end_then_measures(self, manager):
        start, end = recorded(realization_of(Event, manager)), recorded(
            realization_of(Event, manager))
        start._elapsed_ms.return_value = 2.5
        assert start.elapsed_time(end) == 2.5
        end.synchronize.assert_called_once_with()
        start._elapsed_ms.assert_called_once_with(end)

    @pytest.mark.parametrize("timing, record, same_manager, message", [
        ((False, True), (True, True), True, "timing=False"),
        ((True, False), (True, True), True, "timing=False"),
        ((True, True), (False, True), True, "recorded"),
        ((True, True), (True, False), True, "recorded"),
        ((True, True), (True, True), False, "different devices")])
    def test_elapsed_time_refuses(self, manager, timing, record, same_manager, message):
        other = manager if same_manager else mock_of(StreamManager)
        start = realization_of(Event, manager, timing=timing[0])
        end = realization_of(Event, other, timing=timing[1])
        for event, done in zip((start, end), record):
            event.recorded = done
        with pytest.raises(UnigpuError, match=message):
            start.elapsed_time(end)
        start._elapsed_ms.assert_not_called()

    def test_event_elapsed_time_asks_the_start(self):
        start, end = mock_of(Event), mock_of(Event)
        start.elapsed_time.return_value = 4.0
        assert event_elapsed_time(start, end) == 4.0
        start.elapsed_time.assert_called_once_with(end)


class TestTimestampEvent:
    def test_measures_the_difference_of_the_timestamps(self, manager):
        start, end = realization_of(TimestampEvent, manager), realization_of(
            TimestampEvent, manager)
        start.timestamp_ns.return_value = 1_000_000
        end.timestamp_ns.return_value = 3_500_000
        assert start._elapsed_ms(end) == 2.5


class TestHostTimestampEvent:
    def test_is_timestamped_after_its_stream_has_completed(self, manager, stream,
                                                           monkeypatch):
        clock = []
        stream.synchronize.side_effect = lambda: clock.append("synchronized")
        monkeypatch.setattr(streams.time, "perf_counter_ns",
                            lambda: clock.append("read") or 42)
        event = HostTimestampEvent(manager)
        assert not event.query()
        event.record()
        assert clock == ["synchronized", "read"]
        assert event.timestamp_ns() == 42 and event.query()

    def test_is_reached_as_soon_as_recorded(self, manager, stream):
        event = recorded(HostTimestampEvent(manager))
        event.synchronize()
        event.wait(stream)
        stream.synchronize.assert_called_once_with()  # by record() only

    def test_has_no_timestamp_before_being_recorded(self, manager):
        with pytest.raises(UnigpuError, match="not recorded"):
            HostTimestampEvent(manager).timestamp_ns()
