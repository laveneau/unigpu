"""Notes naming the simulated thread of an error (unit: the runtime is mocked)."""

from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.diagnostics import annotate, describe_thread

from ..mocks import mock_of
from .sim_doubles import block_state, thread_runtimes


def test_a_thread_is_described_by_its_indices():
    runtime = thread_runtimes(block_state(mock_of(BlockBarrier)))[2]
    assert describe_thread(runtime) == "(in thread threadIdx=(2, 0, 0), blockIdx=(0, 0, 0))"


def test_a_note_is_added_to_the_error():
    error = ValueError("failed")
    annotate(error, "first")
    annotate(error, "second")
    assert error.__notes__ == ["first", "second"]
