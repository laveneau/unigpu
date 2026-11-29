"""Progress of a thread through its loops (unit: the memory, the watches and the paces are
mocked)."""

import itertools

import pytest

from unigpu.backends.sim.checked import MemoryState
from unigpu.backends.sim.pace import PaceFactory, TurnPace
from unigpu.backends.sim.progress import ProgressWatch, WatchFactory
from unigpu.backends.sim.thread_progress import LoopsProgress, ThreadProgress

from ..mocks import function_of, mock_of


@pytest.fixture
def memory():
    return mock_of(MemoryState, version=1)


@pytest.fixture
def made():
    """The watches, from the first one made to the last one."""
    return []


@pytest.fixture
def watches(made):
    def make(memory):
        made.append(mock_of(ProgressWatch))
        made[-1].stalled.return_value = False
        return made[-1]
    factory = function_of(WatchFactory)
    factory.side_effect = make
    return factory


@pytest.fixture
def paces():
    """The turns of each pace have its number, from 0."""
    numbers = itertools.count()
    factory = function_of(PaceFactory)

    def make(memory):
        pace = mock_of(TurnPace)
        pace.next_turns.return_value = (next(numbers),)
        return pace
    factory.side_effect = make
    return factory


@pytest.fixture
def progress(memory, watches, paces):
    return LoopsProgress(memory, watches, paces)


def capture():
    """Gives the state of the thread, for the mocked watches."""


def test_the_progress_through_the_loops_is_that_of_a_thread():
    assert issubclass(LoopsProgress, ThreadProgress)


def test_each_loop_has_its_own_watch_of_the_memory(progress, memory, watches, made):
    across = list(made)
    for line in (5, 8, 5):
        assert not progress.stalled(line, capture)
    first, second = made[len(across):]
    assert [call.args for call in first.stalled.call_args_list] == [(capture,)] * 2
    second.stalled.assert_called_once_with(capture)
    assert all(call.args == (memory,) for call in watches.call_args_list)
    assert not any(watch.stalled.called for watch in across)


def test_each_loop_has_its_own_pace(progress, memory, paces):
    assert [progress.next_turns(line) for line in (5, 8, 5)] == [(0,), (1,), (0,)]
    assert [call.args for call in paces.call_args_list] == [(memory,)] * 2


def test_the_pace_of_a_loop_starts_again_after_a_barrier(progress):
    assert progress.next_turns(5) == (0,)
    progress.leave_barrier()
    assert progress.next_turns(5) == (1,)


def test_a_thread_that_stalls_alone_is_stuck_until_the_memory_changes(progress, memory, made):
    assert not progress.stalled(5, capture) and not progress.stuck
    made[-1].stalled.return_value = True
    assert progress.stalled(5, capture) and progress.stuck
    memory.version = 2
    assert not progress.stuck


def test_the_first_stop_after_a_barrier_is_watched_across_the_barriers(progress, made):
    (across,) = made
    progress.leave_barrier()
    across.stalled.return_value = True
    assert progress.stalled(5, capture)
    across.stalled.assert_called_once_with(capture)
    assert made == [across]


def test_a_thread_that_stalls_across_the_barriers_is_not_stuck(progress, made):
    progress.leave_barrier()
    made[0].stalled.return_value = True
    assert progress.stalled(5, capture) and not progress.stuck


def test_the_next_stops_after_a_barrier_are_watched_in_their_loop(progress, made):
    progress.leave_barrier()
    progress.stalled(5, capture)
    progress.stalled(5, capture)
    made[0].stalled.assert_called_once_with(capture)
    made[1].stalled.assert_called_once_with(capture)


def test_a_state_seen_before_a_barrier_does_not_make_a_thread_stuck(progress, made):
    progress.stalled(5, capture)
    before = made[-1]
    progress.leave_barrier()
    progress.stalled(5, capture)
    progress.stalled(5, capture)
    before.stalled.assert_called_once_with(capture)
    made[-1].stalled.assert_called_once_with(capture)
    assert made[-1] is not before
