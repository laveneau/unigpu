"""Contract of the block strategies: what the grid executor may expect of every way to run
the threads of a block (Liskov substitution), checked on each realization. The block, its
barrier, the runtimes, their activation and the diagnostics are mocked; each realization
gives the form of the kernel it runs (a function, or its generator version)."""

import pytest

from unigpu.backends.sim import cooperative_thread, executor
from unigpu.backends.sim.barrier import BlockBarrier
from unigpu.backends.sim.cooperative_block import CooperativeBlock
from unigpu.backends.sim.cooperative_thread import GeneratorThread
from unigpu.backends.sim.executor import SequentialBlock, ThreadedBlock
from unigpu.backends.sim.progress import WatchFactory
from unigpu.backends.sim.strategy import BlockStrategy
from unigpu.backends.sim.thread_progress import ProgressFactory

from unit.backends.sim_doubles import (block_state, patched_activation, patched_diagnostics,
                                       thread_runtimes)
from unit.mocks import function_of, mock_of, realizes


class BlockStrategyContract:
    """What every strategy guarantees; a realization gives its module and its kernels."""

    realization: type
    module: object

    def strategy(self):
        """Realization, with its collaborators."""
        return self.realization()

    def kernel(self, body):
        """Kernel run by the strategy, doing ``body(*args)``."""
        return body

    @pytest.fixture
    def activation(self, monkeypatch):
        return patched_activation(monkeypatch, self.module)

    @pytest.fixture
    def annotate(self, monkeypatch):
        return patched_diagnostics(monkeypatch, self.module)

    @pytest.fixture
    def runtimes(self):
        return thread_runtimes(block_state(mock_of(BlockBarrier)))

    def test_it_is_a_block_strategy(self):
        assert realizes(self.realization, BlockStrategy)

    def test_each_thread_runs_the_kernel_once_with_the_arguments_in_its_runtime(
            self, runtimes, activation):
        calls = []
        self.strategy().run(self.kernel(lambda *args: calls.append((activation.rank(), args))),
                            ("a", 2), runtimes)
        assert sorted(calls) == [(0, ("a", 2)), (1, ("a", 2)), (2, ("a", 2))]

    def test_an_empty_block_runs_nothing(self, activation):
        calls = []
        self.strategy().run(self.kernel(lambda: calls.append("run")), (), [])
        assert calls == []

    def test_an_error_is_raised_with_the_thread_that_raised_it(self, runtimes, activation,
                                                               annotate):
        def body():
            if activation.rank() == 1:
                raise ValueError("failed")
        with pytest.raises(ValueError, match="failed") as raised:
            self.strategy().run(self.kernel(body), (), runtimes)
        annotate.assert_called_once_with(raised.value, "thread 1")


class TestSequentialBlock(BlockStrategyContract):
    realization = SequentialBlock
    module = executor


class TestThreadedBlock(BlockStrategyContract):
    realization = ThreadedBlock
    module = executor


class TestCooperativeBlock(BlockStrategyContract):
    realization = CooperativeBlock
    module = cooperative_thread

    def strategy(self):
        return CooperativeBlock(GeneratorThread, function_of(ProgressFactory),
                                function_of(WatchFactory))

    def kernel(self, body):
        def generator(*args):
            body(*args)
            yield from ()
        return generator
