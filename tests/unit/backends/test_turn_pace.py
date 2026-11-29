"""Number of turns of a loop between two stops (unit: the memory is mocked)."""

import pytest

from unigpu.backends.sim.checked import MemoryState
from unigpu.backends.sim.pace import GrowingPace, TurnPace

from ..mocks import mock_of


@pytest.fixture
def memory():
    return mock_of(MemoryState, version=1)


@pytest.fixture
def pace(memory):
    return GrowingPace(memory)


def sizes(pace, count):
    return [len(pace.next_turns()) for _ in range(count)]


def test_a_growing_pace_is_the_pace_of_a_loop():
    assert issubclass(GrowingPace, TurnPace)


def test_the_stops_are_further_and_further_apart_up_to_a_limit(pace):
    assert sizes(pace, 6) == [30, 30, 30, 240, 240, 240]


def test_each_group_is_a_multiple_of_the_previous_ones(pace):
    """Two stops are then a multiple of a short cycle apart, whatever their groups."""
    groups = sizes(pace, 5)
    assert all(after % before == 0 for before, after in zip(groups, groups[1:]))


def test_the_stops_are_close_again_when_the_memory_changes(pace, memory):
    sizes(pace, 5)
    memory.version = 2
    assert sizes(pace, 4) == [30, 30, 30, 240]


def test_the_turns_are_made_once(memory):
    assert GrowingPace(memory).next_turns() is GrowingPace(memory).next_turns()
