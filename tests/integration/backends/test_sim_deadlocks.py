"""Deadlocks in the simulator: infinite waits are detected, waits that end are not, and the
kernels whose loops cannot be followed run as without this detection."""

import inspect
import signal

import numpy as np
import pytest

import unigpu as gpu
from unigpu.backends.sim.cooperative_block import CooperativeBlock
from unigpu.backends.sim.executor import SequentialBlock
from unigpu.backends.sim.provider import execution_planner, grid_executor
from unigpu.core.launch import LaunchParameters

THREADS = 64
TIME_LIMIT = 60  # seconds


@pytest.fixture(autouse=True)
def time_limit():
    """A kernel that hangs makes its test fail (where the system has alarms)."""
    def too_long(signum, frame):
        raise TimeoutError("the kernel hangs")
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    previous = signal.signal(signal.SIGALRM, too_long)
    signal.alarm(TIME_LIMIT)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def run(kernel, threads=THREADS, blocks=1):
    """Results of the threads and shared values of ``kernel``."""
    out, m = np.zeros(threads * blocks, np.int32), np.zeros(4, np.int32)
    grid_executor().run(kernel, LaunchParameters.create((blocks, threads)), [out, m])
    return out, m


def line_of(function, text):
    """Number, in the file, of the only line of ``function`` that contains ``text``."""
    lines, first = inspect.getsourcelines(function)
    (line,) = [first + i for i, line in enumerate(lines) if text in line]
    return line


# ----- waits that end

def a_warp_waits_for_the_next_one(out, m):
    if gpu.threadIdx.x < gpu.warpsize:
        while m[0] == 0:
            gpu.syncwarp()
    else:
        gpu.syncwarp()
        m[0] = 1
    out[gpu.threadIdx.x] = 1


def a_thread_waits_for_a_later_one(out, m):
    i = gpu.threadIdx.x
    while i == 0 and m[0] == 0:
        pass
    if i == 40:
        m[0] = 1
    out[i] = 1


def threads_wait_for_their_turn(out, m):
    i = gpu.threadIdx.x
    while m[0] != gpu.blockDim.x - 1 - i:
        pass
    m[0] += 1
    out[i] = 1


def a_lock_is_released(out, m):
    while gpu.atomic.cas(m, 1, 0, 1) != 0:
        pass
    m[2] += 1
    gpu.atomic.exch(m, 1, 0)
    out[gpu.threadIdx.x] = 1


@gpu.jit(device=True)
def wait_for_flag(m):
    while m[0] == 0:
        pass
    return m[0]


def a_device_function_waits(out, m):
    i = gpu.threadIdx.x
    if i == 63:
        m[0] = 1
    out[i] = wait_for_flag(m)


# ----- loops that end without changing the memory

def a_long_loop(out, m):
    n = 0
    while n < 5000:
        n += 1
    out[gpu.threadIdx.x] = 1


def a_wait_with_a_limit(out, m):
    tries = 0
    while m[0] == 0 and tries < 5000:
        tries += 1
    out[gpu.threadIdx.x] = 1


def a_reused_loop_variable(out, m):
    for i in range(1000):
        i *= 0
        j = 0
        while j < 150:
            j += 1
        j = 0
        gpu.syncwarp()
    out[gpu.threadIdx.x] = 1


def only_the_sign_of_zero_changes(out, m):
    x, n = 0.0, 0
    while n < 1:
        turns = 0
        while turns < 110:  # stops once
            turns += 1
        if str(x) == "-0.0":
            n = 1
        x = -x
    out[gpu.threadIdx.x] = 1


def threads_count_for_the_others(out, m):
    i = gpu.threadIdx.x
    left = 1000 if i == 3 else 0
    while gpu.syncthreads_count(left) > 0:
        if i == 3:
            left -= 1
    out[i] = 1


def a_list_changes(out, m):
    seen = []
    while len(seen) < 1000:
        seen.append(0)
    out[gpu.threadIdx.x] = 1


@pytest.mark.parametrize("kernel", [
    a_warp_waits_for_the_next_one, a_thread_waits_for_a_later_one, threads_wait_for_their_turn,
    a_lock_is_released, a_device_function_waits, a_long_loop, a_wait_with_a_limit,
    a_reused_loop_variable, only_the_sign_of_zero_changes, threads_count_for_the_others,
    a_list_changes,
], ids=lambda kernel: kernel.__name__)
def test_a_wait_or_a_loop_that_ends_is_not_a_deadlock(kernel):
    assert isinstance(execution_planner().plan(kernel)[1], CooperativeBlock)
    assert (run(kernel)[0] == 1).all()


# ----- deadlocks

def nobody_raises_the_flag(out, m):
    if gpu.threadIdx.x < gpu.warpsize:
        while m[0] == 0:  # wait
            gpu.syncwarp()


def the_flag_is_raised_after_the_barrier(out, m):
    if gpu.threadIdx.x == 5:
        while m[0] == 0:  # wait
            pass
    gpu.syncthreads()
    m[0] = 1


def a_lock_is_never_released(out, m):
    while gpu.atomic.cas(m, 1, 0, 1) != 0:  # wait
        pass


def two_locks_in_opposite_orders(out, m):
    i = gpu.threadIdx.x
    if i < 2:
        while gpu.atomic.cas(m, i, 0, 1) != 0:
            pass
    gpu.syncthreads()
    if i < 2:
        while gpu.atomic.cas(m, 1 - i, 0, 1) != 0:  # wait
            pass


def a_wait_at_the_barrier_of_the_block(out, m):
    while m[0] == 0:  # wait
        gpu.syncthreads()


def the_same_value_is_written_again(out, m):
    while m[1] == 0:  # wait
        m[0] = 1


def a_cycle_of_several_turns(out, m):
    n = 0
    while m[0] == 0:  # wait
        n = (n + 1) % 7


def a_wait_for_the_next_block(out, m):
    if gpu.blockIdx.x == 0:
        while m[0] == 0:  # wait
            pass
    m[0] = 1


@pytest.mark.parametrize("kernel, waiting", [
    (nobody_raises_the_flag, 32), (the_flag_is_raised_after_the_barrier, 1),
    (a_lock_is_never_released, 63), (two_locks_in_opposite_orders, 2),
    (a_wait_at_the_barrier_of_the_block, 64), (the_same_value_is_written_again, 64),
    (a_cycle_of_several_turns, 64), (a_wait_for_the_next_block, 64),
], ids=lambda value: getattr(value, "__name__", ""))
def test_a_deadlock_tells_where_the_threads_wait(kernel, waiting):
    with pytest.raises(gpu.DeadlockError) as error:
        run(kernel, blocks=2)
    plural = "s" if waiting > 1 else ""
    line = line_of(kernel, "# wait")
    assert f"{waiting} thread{plural} at line {line} (while)" in str(error.value)


def test_a_deadlock_designates_a_thread_that_waits_and_the_others():
    with pytest.raises(gpu.DeadlockError) as error:
        run(the_flag_is_raised_after_the_barrier)
    line = line_of(the_flag_is_raised_after_the_barrier, "syncthreads")
    assert f"63 threads at line {line} (syncthreads)" in str(error.value)
    assert "threadIdx=(5, 0, 0), blockIdx=(0, 0, 0)" in "".join(error.value.__notes__)


def test_a_deadlock_in_a_block_of_the_largest_size_is_found():
    with pytest.raises(gpu.DeadlockError, match="1023 threads"):
        run(a_lock_is_never_released, threads=1024)


# ----- order of the threads

def a_long_loop_before_a_missing_barrier(out, m):
    tile = gpu.shared.array(THREADS, gpu.int32)
    i = gpu.threadIdx.x
    tile[i] = i + 1
    n = 0
    while n < 1000:
        n += 1
    gpu.syncwarp()
    out[i] = tile[(i + gpu.warpsize) % gpu.blockDim.x]


def test_a_long_loop_does_not_hide_a_missing_barrier():
    out, _ = run(a_long_loop_before_a_missing_barrier)
    assert (out[:32] == 0).all()  # the next warp has not written yet


# ----- kernels whose loops cannot be followed

def a_lambda(out, m):
    double = lambda x: 2 * x
    n = 1
    while n < 1000:
        n = double(n)
    out[gpu.threadIdx.x] = 1


def a_lambda_and_a_barrier(out, m):
    a_lambda(out, m)
    nothing = lambda: None
    nothing()
    gpu.syncthreads()


@gpu.jit(device=True)
def power_of_two(n):
    k = 0
    while k < 0:
        k += 1
    return 1 if n == 0 else 2 * power_of_two(n - 1)


def a_recursive_function(out, m):
    out[gpu.threadIdx.x] = power_of_two(3) - 7


@gpu.jit(device=True)
def is_even(n):
    while n < 0:
        n += 2
    return 1 if n == 0 else is_odd(n - 1)


@gpu.jit(device=True)
def is_odd(n):
    while n < 0:
        n += 2
    return 0 if n == 0 else is_even(n - 1)


def two_recursive_functions(out, m):
    while m[0] < 0:
        pass
    out[gpu.threadIdx.x] = is_even(10) + is_odd(10)


def a_hidden_value(out, m):
    out[gpu.threadIdx.x] = m[0] + gpu.syncthreads_count(1) - 63


@pytest.mark.parametrize("kernel, strategy", [
    (a_lambda, SequentialBlock), (a_lambda_and_a_barrier, CooperativeBlock),
    (a_hidden_value, CooperativeBlock),
], ids=lambda value: value.__name__)
def test_a_kernel_whose_loops_cannot_be_followed_runs_without_the_detection(kernel, strategy):
    assert isinstance(execution_planner().plan(kernel)[1], strategy)
    assert (run(kernel)[0] == 1).all()


@pytest.mark.parametrize("kernel", [a_recursive_function, two_recursive_functions])
def test_recursive_functions_without_barrier_still_run(kernel):
    assert (run(kernel)[0] == 1).all()


def test_a_kernel_without_source_still_runs():
    namespace = {"gpu": gpu}
    exec("def k(out, m):\n    n = 0\n    while n < 10:\n        n += 1\n"
         "    out[gpu.threadIdx.x] = 1\n", namespace)
    assert isinstance(execution_planner().plan(namespace["k"])[1], SequentialBlock)
    assert (run(namespace["k"])[0] == 1).all()


def test_a_kernel_whose_source_is_an_expression_still_runs():
    kernel = [lambda out, m: None,
              lambda out, m: out.__setitem__(gpu.threadIdx.x, 1)][1]
    assert (run(kernel)[0] == 1).all()
