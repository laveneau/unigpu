"""Cooperative simulator: kernels with barriers rewritten as generators, without system threads."""

import threading

import numpy as np
import pytest

import unigpu as gpu
from unigpu import syncthreads
from unigpu.backends.sim.barrier_requests import BarrierVote, barrier_request
from unigpu.backends.sim.cooperative import CooperativeCompiler, CooperativeUnavailableError
from unigpu.backends.sim.cooperative_block import CooperativeBlock
from unigpu.backends.sim.executor import SequentialBlock, ThreadedBlock
from unigpu.backends.sim.loops import KeptLoops
from unigpu.backends.sim.provider import execution_planner, grid_executor
from unigpu.compiler.source import SourceReader
from unigpu.core.launch import LaunchParameters
from unigpu.errors import UnigpuError
from unigpu.lang import stubs

from unit.mocks import function_of

BLOCK = 8


@gpu.jit(device=True)
def staged_load(src, dst, i):
    dst[gpu.threadIdx.x] = src[i]
    gpu.syncthreads()
    return dst[BLOCK - 1 - gpu.threadIdx.x]


def reverse_kernel(a, out):
    buffer = gpu.shared.array(BLOCK, gpu.float32)
    i = gpu.grid(1)
    out[i] = staged_load(a, buffer, i)


def vote_kernel(values, out):
    tid = gpu.threadIdx.x
    positive = int(values[gpu.grid(1)] > 0)
    count = gpu.syncthreads_count(positive)
    every = gpu.syncthreads_and(positive)
    some = stubs.syncthreads_or(positive)
    syncthreads()
    if tid == 0:
        out[0], out[1], out[2] = count, every, some


def divergent_kernel(a):
    if gpu.threadIdx.x < 4:
        gpu.syncthreads()
    else:
        gpu.syncthreads()


def early_exit_kernel(a):
    if gpu.threadIdx.x >= 4:
        return
    a[gpu.threadIdx.x] = 1
    gpu.syncthreads()
    a[gpu.threadIdx.x + 4] = 2


def failing_after_barrier(a):
    gpu.syncthreads()
    a[gpu.threadIdx.x + 100] = 1  # out of bounds


def shadowed(a):
    gpu = None  # noqa: F841 - local variable that shadows the module
    local_function = abs
    local_function(1)
    syncthreads()


def comprehension_barrier(a):
    [gpu.syncthreads() for _ in range(2)]


def run(kernel, args, threads=BLOCK, blocks=1):
    grid_executor().run(kernel, LaunchParameters.create((blocks, threads)), args)


def checked(array):
    from unigpu.backends.sim.checked import NumberedMemory, checked as wrap
    return wrap(array, NumberedMemory())


@pytest.fixture
def no_threads(monkeypatch):
    """Simulate a platform without threads (Pyodide)."""
    def refuse(self):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(threading.Thread, "start", refuse)


def test_barrier_kernels_need_no_thread(no_threads):
    a = checked(np.arange(2 * BLOCK, dtype=np.float32))
    out = checked(np.zeros(2 * BLOCK, np.float32))
    run(reverse_kernel, [a, out], blocks=2)
    np.testing.assert_array_equal(out, np.arange(16).reshape(2, BLOCK)[:, ::-1].ravel())


def test_votes(no_threads):
    values = checked(np.array([1, -1, 1, 1, 1, 1, 1, 1], np.float32))
    out = checked(np.zeros(3, np.int32))
    run(vote_kernel, [values, out])
    np.testing.assert_array_equal(out, [7, 0, 1])


def test_plans():
    planner = execution_planner()
    assert isinstance(planner.plan(reverse_kernel)[1], CooperativeBlock)
    assert isinstance(planner.plan(lambda a: None)[1], SequentialBlock)
    assert isinstance(planner.plan(comprehension_barrier)[1], ThreadedBlock)


def test_divergent_barriers_are_detected():
    with pytest.raises(gpu.DivergentBarrierError, match="line"):
        run(divergent_kernel, [checked(np.zeros(BLOCK))])


def test_threads_may_exit_before_a_barrier():
    a = checked(np.zeros(BLOCK, np.int32))
    run(early_exit_kernel, [a])
    np.testing.assert_array_equal(a, [1, 1, 1, 1, 2, 2, 2, 2])


def test_errors_keep_the_original_line_number():
    import inspect
    with pytest.raises(IndexError) as error:
        run(failing_after_barrier, [checked(np.zeros(BLOCK))])
    expected = inspect.getsourcelines(failing_after_barrier)[1] + 2
    frames = [entry for entry in error.traceback if entry.name == "failing_after_barrier"]
    assert frames and frames[-1].lineno + 1 == expected  # 0-based line numbers in pytest
    assert "threadIdx=(0, 0, 0)" in "".join(error.value.__notes__)


def test_local_names_are_not_resolved():
    generator = CooperativeCompiler(KeptLoops).compile(shadowed)
    assert generator is not None  # syncthreads (global) rewritten, gpu (local) ignored


def test_compilation_is_cached():
    compiler = CooperativeCompiler(KeptLoops)
    assert compiler.compile(reverse_kernel) is compiler.compile(reverse_kernel)


def test_kernels_without_source_fall_back_to_threads():
    namespace = {"gpu": gpu}
    exec("def k(a):\n    gpu.syncthreads()\n", namespace)
    with pytest.raises(CooperativeUnavailableError):
        CooperativeCompiler(KeptLoops).compile(namespace["k"])
    assert isinstance(execution_planner().plan(namespace["k"])[1], ThreadedBlock)


def test_a_source_that_cannot_be_read_falls_back():
    sources = function_of(SourceReader)
    sources.side_effect = UnigpuError("source not found")
    with pytest.raises(CooperativeUnavailableError, match="source not found"):
        CooperativeCompiler(KeptLoops, sources).compile(reverse_kernel)
    sources.assert_called_once_with(reverse_kernel)


def test_unresolvable_barriers_fall_back():
    def dynamic(a):
        getattr(gpu, "syncthreads")()

    with pytest.raises(CooperativeUnavailableError, match="not found"):
        CooperativeCompiler(KeptLoops).compile(dynamic)


@gpu.jit(device=True)
def recursive_barrier(n):
    gpu.syncthreads()
    if n > 0:
        recursive_barrier(n - 1)


def recursive_kernel(a):
    recursive_barrier(2)


def test_recursive_device_functions_fall_back():
    with pytest.raises(CooperativeUnavailableError, match="recursion"):
        CooperativeCompiler(KeptLoops).compile(recursive_kernel)


def test_barrier_requests():
    assert barrier_request("syncthreads", None, 3) == BarrierVote("syncthreads", 0, 3)
    vote = barrier_request("syncthreads_count", np.int32(5), 4)
    assert vote.contribution == 1 and vote.reply(6, 8) == 6
    assert barrier_request("syncthreads_and", 1, 1).reply(8, 8) == 1
    assert barrier_request("syncthreads_or", 0, 1).reply(0, 8) == 0
    assert barrier_request("syncthreads", None, 1).reply(3, 8) is None
    with pytest.raises(TypeError, match="integer"):
        barrier_request("syncthreads_count", True, 1)


def kernel_without_source(code):
    namespace = {"gpu": gpu}
    exec(code, namespace)
    return namespace["k"]


def test_threaded_fallback_runs_barrier_kernels():
    k = kernel_without_source(
        "def k(a):\n"
        "    t = gpu.shared.array(4, gpu.int32)\n"
        "    t[gpu.threadIdx.x] = gpu.threadIdx.x\n"
        "    gpu.syncthreads()\n"
        "    a[gpu.threadIdx.x] = t[3 - gpu.threadIdx.x] + gpu.syncthreads_count(1)\n")
    a = np.zeros(4, np.int32)
    run(k, [checked(a)], threads=4)
    np.testing.assert_array_equal(a, [7, 6, 5, 4])


def test_threaded_fallback_reports_errors():
    k = kernel_without_source(
        "def k(a):\n"
        "    if gpu.threadIdx.x == 2:\n"
        "        raise ValueError('failure')\n"
        "    gpu.syncthreads()\n")
    with pytest.raises(ValueError, match="failure") as error:
        run(k, [None], threads=4)
    assert "threadIdx=(2, 0, 0)" in "".join(error.value.__notes__)


def test_threaded_fallback_without_configurable_stack(monkeypatch):
    def refuse(size=None):
        if size is not None:
            raise ValueError("size imposed")
        return 0

    monkeypatch.setattr(threading, "stack_size", refuse)
    k = kernel_without_source("def k(a):\n    gpu.syncthreads()\n")
    run(k, [None], threads=2)


def test_numpy_writes_bypass_the_checks():
    array = checked(np.zeros(4))
    namespace = {"__name__": "numpy.fake", "array": array}
    exec("def write():\n    array[0:2] = 5\n", namespace)
    namespace["write"]()
    np.testing.assert_array_equal(np.asarray(array), [5, 5, 0, 0])
