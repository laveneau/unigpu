"""Test doubles of the simulator: the runtimes of the threads, their activation and the
diagnostics of their errors."""

import threading
from contextlib import contextmanager

from unigpu.backends.sim.checked import MemoryState
from unigpu.backends.sim.cooperative_thread import CooperativeThread
from unigpu.backends.sim.runtime import BlockState, ThreadRuntime
from unigpu.lang.runtime import Geometry

from ..dims_doubles import dims
from ..mocks import mock_of, patched


def thread_runtimes(block, count=3, warpsize=32):
    """Mocks of the runtimes of ``count`` threads of the first block, sharing ``block``, in
    warps of ``warpsize`` threads."""
    def runtime(x):
        geometry = {Geometry.THREAD_IDX: dims(x, 0, 0), Geometry.BLOCK_IDX: dims(0, 0, 0)}
        thread = mock_of(ThreadRuntime, block=block, warp=x // warpsize)
        thread.geometry.side_effect = geometry.__getitem__
        return thread
    return [runtime(x) for x in range(count)]


def block_state(barrier):
    """Mock of the state of a block, with its ``barrier`` and its memory."""
    return mock_of(BlockState, barrier=barrier, memory=mock_of(MemoryState))


class Activation:
    """Stands for ``activated``: remembers the runtime active in each system thread."""

    def __init__(self):
        self._state = threading.local()

    @contextmanager
    def activated(self, runtime):
        previous = getattr(self._state, "runtime", None)
        self._state.runtime = runtime
        try:
            yield runtime
        finally:
            self._state.runtime = previous

    def rank(self):
        """Index along x of the thread whose runtime is active."""
        return self._state.runtime.geometry(Geometry.THREAD_IDX).x


def patched_activation(monkeypatch, module):
    """The activation of the runtimes in ``module`` is an :class:`Activation`."""
    activation = Activation()
    patched(monkeypatch, module, "activated", side_effect=activation.activated)
    return activation


def cooperative_thread(activation, runtime, generator):
    """Mock of a thread that runs ``generator`` up to each of its stops, as the active one of
    ``activation``. Its state is the request of its stop."""
    thread = mock_of(CooperativeThread, runtime=runtime, request=None, ready=True,
                     stuck=False)
    thread.state.side_effect = lambda: thread.request
    thread.reply = None

    def resume(reply=None):
        thread.reply, thread.ready = reply, True

    def run():
        assert thread.ready
        thread.ready = False
        with activation.activated(runtime):
            thread.request = next_request(generator, thread.reply)

    thread.resume.side_effect, thread.run.side_effect = resume, run
    return thread


def next_request(generator, reply):
    """Next request of ``generator``, or ``None`` at its end."""
    try:
        return generator.send(reply)
    except StopIteration:
        return None


def patched_diagnostics(monkeypatch, module):
    """``describe_thread`` names the rank of the thread; returns the mock of ``annotate``."""
    patched(monkeypatch, module, "describe_thread",
            side_effect=lambda runtime: f"thread {runtime.geometry(Geometry.THREAD_IDX).x}")
    return patched(monkeypatch, module, "annotate")
