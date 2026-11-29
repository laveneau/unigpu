"""Notes naming the simulated thread of an error (unit: the runtime is mocked)."""

from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.diagnostics import annotate, describe_thread

from ..mocks import mock_of
from .sim_doubles import block_state, thread_runtimes


def test_a_thread_is_described_by_its_indices():
    runtime = thread_runtimes(block_state(mock_of(BlockBarrier)))[2]
    assert describe_thread(runtime) == "(in thread threadIdx=(2, 0, 0), blockIdx=(0, 0, 0))"


class ErrorWithNotes(Exception):
    """Error of Python 3.11 and later."""

    def __init__(self):
        super().__init__()
        self.noted = []

    def add_note(self, note):
        self.noted.append(note)


class ErrorWithoutNotes(Exception):
    """Error before Python 3.11: ``add_note`` does not exist."""

    @property
    def add_note(self):
        raise AttributeError("add_note")


def test_an_error_is_given_its_notes():
    error = ErrorWithNotes()
    annotate(error, "first")
    annotate(error, "second")
    assert error.noted == ["first", "second"]


def test_the_notes_are_kept_on_an_error_that_takes_none():
    error = ErrorWithoutNotes()
    annotate(error, "first")
    annotate(error, "second")
    assert error.__notes__ == ["first", "second"]
