"""Thread of a block that runs from one stop to the next (unit: the block, the runtime, its
activation, the requests, the progress, the arrays, the dimensions and the diagnostics are
mocked; the kernels are generators written by hand)."""

import math

import numpy as np
import pytest

from unigpu.backends.sim import cooperative_thread as module
from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.barrier_requests import LOOP, BarrierRequest
from unigpu.backends.sim.checked import CheckedArray
from unigpu.backends.sim.cooperative_thread import CooperativeThread, GeneratorThread
from unigpu.backends.sim.thread_progress import ThreadProgress

from ..dims_doubles import dims
from ..mocks import mock_of
from .sim_doubles import block_state, patched_activation, patched_diagnostics, thread_runtimes


@pytest.fixture
def activation(monkeypatch):
    return patched_activation(monkeypatch, module)


@pytest.fixture
def runtime():
    return thread_runtimes(block_state(mock_of(BlockBarrier)))[2]


@pytest.fixture
def progress():
    return mock_of(ThreadProgress)


def barrier(contribution=0):
    return mock_of(BarrierRequest, kind="syncthreads", contribution=contribution)


def loop(line=7):
    return mock_of(BarrierRequest, kind=LOOP, line=line, contribution=0)


@pytest.fixture
def thread_of(runtime, progress, activation):
    """Makes the thread that runs a generator."""
    return lambda generator: GeneratorThread(runtime, generator, progress)


def test_a_generator_thread_is_a_cooperative_thread():
    assert issubclass(GeneratorThread, CooperativeThread)


def test_a_thread_runs_in_its_runtime_up_to_its_next_barrier(thread_of, runtime, activation):
    stop, ranks = barrier(), []

    def kernel():
        ranks.append(activation.rank())
        yield stop
        ranks.append("never")

    thread = thread_of(kernel())
    assert (thread.runtime, thread.request, thread.ready) == (runtime, None, True)
    thread.run()
    assert (thread.request, thread.ready, ranks) == (stop, False, [2])


def test_a_resumed_thread_gets_the_reply_of_its_barrier_once(thread_of):
    replies = []

    def kernel():
        replies.append((yield barrier()))
        replies.append((yield barrier()))

    thread = thread_of(kernel())
    thread.run()
    thread.resume(5)
    assert thread.ready
    thread.run()
    thread.resume()
    thread.run()
    assert replies == [5, None] and thread.request is None and not thread.ready


def test_a_thread_goes_on_in_its_loop_until_it_stalls(thread_of, progress):
    stops, replies = [loop() for _ in range(4)], []
    progress.stalled.side_effect = [False, False, True, True]
    progress.next_turns.side_effect = [(0,), (0, 1), (0, 1, 2)]

    def kernel():
        yield barrier()
        for stop in stops:
            replies.append((yield stop))

    thread = thread_of(kernel())
    thread.run()
    progress.stalled.assert_not_called()
    thread.resume(5)
    thread.run()
    assert thread.request is stops[2] and replies == [(0,), (0, 1)] and not thread.ready
    progress.stalled.assert_called_with(7, thread.state)
    thread.resume()
    thread.run()
    assert thread.request is stops[3] and replies == [(0,), (0, 1), (0, 1, 2)]
    progress.next_turns.assert_called_with(7)


def test_the_progress_knows_when_the_thread_leaves_a_barrier(thread_of, progress):
    progress.stalled.return_value = True

    def kernel():
        yield barrier()
        yield loop()
        yield barrier()

    thread, left = thread_of(kernel()), []
    for _ in range(4):
        progress.leave_barrier.reset_mock()
        thread.run()
        left.append(progress.leave_barrier.called)
    assert left == [False, True, False, True]


@pytest.mark.parametrize("stuck", [True, False])
def test_a_thread_is_stuck_as_its_progress_tells(thread_of, progress, stuck):
    progress.stuck = stuck
    assert thread_of(iter(())).stuck is stuck


def test_a_thread_that_leaves_its_loop_goes_on_to_its_next_barrier(thread_of, progress):
    progress.stalled.return_value = False
    stop = barrier()

    def kernel():
        yield loop()
        yield stop

    thread = thread_of(kernel())
    thread.run()
    assert thread.request is stop
    progress.stalled.assert_called_once_with(7, thread.state)


def test_an_error_tells_the_thread_that_raised_it(thread_of, monkeypatch):
    annotate = patched_diagnostics(monkeypatch, module)

    def kernel():
        yield barrier()
        raise ValueError("failed")

    thread = thread_of(kernel())
    thread.run()
    with pytest.raises(ValueError, match="failed") as raised:
        thread.run()
    annotate.assert_called_once_with(raised.value, "thread 2")


def keeping_its_replies():
    """Kernel whose only variable is the last reply."""
    value = None
    while True:
        value = yield barrier()  # noqa: F841 - part of the state


def same_state(thread_of, first, second):
    """Is the state of a thread the same with ``first``, then ``second``, in its variable?"""
    thread, states = thread_of(keeping_its_replies()), []
    thread.run()
    for value in (first, second):
        thread.resume(value)
        thread.run()
        states.append(thread.state())
    return states[0] == states[1]


ARRAY, DIMS = mock_of(CheckedArray), dims(1, 2, 3)


@pytest.mark.parametrize("value", [
    True, 5, "text", None, 1.5, math.nan, range(3), (1, (2.0, "a")), np.float32(1.5),
    np.bool_(True), np.float64("nan"), ARRAY, DIMS, math,
], ids=repr)
def test_the_same_value_gives_the_same_state(thread_of, value):
    assert same_state(thread_of, value, value)


@pytest.mark.parametrize("first, second", [
    (1, 2), (1, True), (1, 1.0), (0.0, -0.0), (np.float32(0), np.float32(-0.0)),
    (1.0, np.float64(1)), (np.int32(1), np.int64(1)), (range(0), range(1, 1)),
    ((0.0,), (-0.0,)), (ARRAY, mock_of(CheckedArray)), (ARRAY, 1), (1, ARRAY),
], ids=repr)
def test_different_values_give_different_states(thread_of, first, second):
    assert not same_state(thread_of, first, second)


@pytest.mark.parametrize("value", [[1], {}, np.zeros(2), object(), np.zeros(1, "i4,i4")[0]],
                         ids=lambda value: type(value).__name__)
def test_a_value_that_may_change_never_gives_the_same_state(thread_of, value):
    assert not same_state(thread_of, value, value)


def test_the_position_in_the_kernel_is_part_of_the_state(thread_of):
    def kernel():
        yield barrier()
        yield barrier()

    thread = thread_of(kernel())
    thread.run()
    first = thread.state()
    assert thread.state() == first
    thread.run()
    assert thread.state() != first


def contributing_its_replies():
    """Kernel without variables: it gives each reply that it gets to its next barrier."""
    while True:
        yield barrier((yield barrier()))


def test_the_contribution_to_a_barrier_is_part_of_the_state(thread_of):
    thread, states = thread_of(contributing_its_replies()), []
    for contribution in (0, 1, 0):
        thread.run()
        thread.resume(contribution)
        thread.run()
        states.append(thread.state())
        thread.resume()
    assert states[0] != states[1] and states[0] == states[2]


def test_the_pace_of_the_loops_is_not_part_of_the_state(thread_of):
    def kernel():
        while True:
            _ug_pace_0 = yield barrier()

    thread, states = thread_of(kernel()), []
    thread.run()
    for turns in ((0, 1), (0, 1, 2)):
        thread.resume(turns)
        thread.run()
        states.append(thread.state())
    assert states[0] == states[1]


def device(n):
    """Device function with a barrier."""
    yield barrier()


def calling_a_device_function():
    """Kernel that calls a device function at two places, with two values."""
    while True:
        yield from device(1)
        yield from device(1)
        yield from device(2)


def test_the_variables_of_the_called_functions_are_part_of_the_state(thread_of):
    thread, states = thread_of(calling_a_device_function()), []
    for _ in range(6):
        thread.run()
        states.append(thread.state())
    assert states[0] != states[1] != states[2] != states[0]
    assert states[3:] == states[:3]


def test_the_kept_objects_can_be_hashed_by_their_identity(thread_of):
    def kernel(array):
        yield barrier()

    thread = thread_of(kernel(ARRAY))
    thread.run()
    assert hash(thread.state()) == hash(thread.state())
