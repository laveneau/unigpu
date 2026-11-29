"""Detection of a state that comes back (unit: the state of the memory is mocked)."""

import itertools

import pytest

from unigpu.backends.sim.checked import MemoryState
from unigpu.backends.sim.progress import ProgressWatch, RepeatedState

from ..mocks import mock_of


@pytest.fixture
def memory():
    return mock_of(MemoryState, version=1)


@pytest.fixture
def watch(memory):
    return RepeatedState(memory)


def turns_before_stalling(watch, states):
    """Number of states given to ``watch`` up to the one that stalls."""
    return next(turn for turn, state in enumerate(states, start=1)
                if watch.stalled(lambda: state))


def test_a_repeated_state_is_a_progress_watch():
    assert issubclass(RepeatedState, ProgressWatch)


def test_the_same_state_twice_is_stalled(watch):
    assert not watch.stalled(lambda: "state")
    assert watch.stalled(lambda: "state") and watch.stalled(lambda: "state")


def test_states_that_never_come_back_are_not_stalled(watch):
    assert not any(watch.stalled(lambda: turn) for turn in range(1000))


@pytest.mark.parametrize("before, period", [(0, 2), (0, 7), (5, 3), (100, 64)])
def test_a_cycle_of_any_length_is_stalled(watch, before, period):
    states = itertools.chain(range(-before, 0), itertools.cycle(range(period)))
    assert turns_before_stalling(watch, states) <= 4 * (before + period)


def test_a_state_seen_before_the_memory_changed_proves_nothing(watch, memory):
    assert not watch.stalled(lambda: "state")
    memory.version = 2
    assert not watch.stalled(lambda: "state")
    assert not watch.stalled(lambda: "state")
    assert watch.stalled(lambda: "state")


def test_the_state_is_not_read_when_the_memory_has_changed(watch, memory):
    memory.version = 2

    def unread():
        raise AssertionError("state read")
    assert not watch.stalled(unread)


def test_a_cycle_is_found_soon_after_a_long_progress(watch, memory):
    for turn in range(1000):
        watch.stalled(lambda: turn)
    memory.version = 2
    assert turns_before_stalling(watch, itertools.repeat("state")) <= 3
