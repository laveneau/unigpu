"""Quick self-test of a device, without pytest (iPad, Colab, teaching lab...).

    python -m unigpu.selftest              # best available device
    python -m unigpu.selftest metal        # Apple GPU (Mac, iPad)
    python -m unigpu.selftest cuda         # NVIDIA GPU
    python -m unigpu.selftest all          # every detected device

From a notebook or Pythonista: ``import unigpu.selftest as t; t.main(["metal"])``.

Each check launches a small kernel, compares its result with NumPy and
prints "OK" or the error it hit. Data are ``float32`` and ``int32`` so that
everything also works on Metal (no ``float64``).
"""

from __future__ import annotations

import math
import platform
import sys
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from . import api
from ._version import __version__
from .core.device import Device
from .dispatcher import jit
from .lang import atomic, const, float32, grid, gridsize, shared, syncthreads
from .lang import syncthreads_count, threadIdx

#: Block size used by the checks.
BLOCK = 64
#: Coefficients copied to constant memory.
WEIGHTS = np.array([0.25, 0.5, 0.25], dtype=np.float32)
#: Number of histogram bins.
BINS = 8


@jit
def vector_add(a, b, out):
    """Add two vectors, one element per thread.

    :param a: first vector.
    :param b: second vector.
    :param out: their sum.
    """
    i = grid(1)
    if i < out.size:
        out[i] = a[i] + b[i]


@jit
def grid_2d(out):
    """Write the coordinates of each element, as ``y * 100 + x``.

    :param out: array with two dimensions.
    """
    x, y = grid(2)
    if y < out.shape[0] and x < out.shape[1]:
        out[y, x] = y * 100 + x


@jit(device=True)
def sum_in_block(cache, tid):
    """Add the values of the block up into ``cache[0]``, by halves.

    :param cache: shared array, with one value per thread, modified by the sum.
    :param tid: index of the thread in its block.
    """
    step = BLOCK // 2
    while step > 0:
        if tid < step:
            cache[tid] += cache[tid + step]
        syncthreads()
        step //= 2


@jit
def block_sum(a, partial):
    """Add the values of each block up, in shared memory.

    :param a: values to add.
    :param partial: sum of each block.
    """
    cache = shared.array(BLOCK, float32)
    tid = threadIdx.x
    i = grid(1)
    cache[tid] = a[i] if i < a.size else 0
    syncthreads()
    sum_in_block(cache, tid)
    if tid == 0:
        partial[grid(1) // BLOCK] = cache[0]


@jit
def histogram(data, hist):
    """Count the values; each thread goes through the data with a stride.

    :param data: values, which are indices of ``hist``.
    :param hist: number of occurrences of each value, to which the kernel adds.
    """
    for i in range(grid(1), data.size, gridsize(1)):
        atomic.add(hist, data[i], 1)


@jit
def float_sum(values, total):
    """Add all the values up, one element per thread.

    :param values: values to add.
    :param total: array of one element, to which the kernel adds.
    """
    i = grid(1)
    if i < values.size:
        atomic.add(total, 0, values[i])


@jit(device=True)
def squared(x):
    """Compute the square of a number.

    :param x: the number.
    :return: its square.
    """
    return x * x


@jit
def device_call(a, out):
    """Compute ``a² + 1``, with a device function.

    :param a: the values.
    :param out: the results.
    """
    i = grid(1)
    if i < a.size:
        out[i] = squared(a[i]) + 1


@jit
def dynamic_reverse(a, out):
    """Reverse the values of each block, through dynamic shared memory.

    :param a: values, as many as threads.
    :param out: values in the reverse order within each block.
    """
    buffer = shared.array(0, float32)
    tid = threadIdx.x
    buffer[tid] = a[grid(1)]
    syncthreads()
    out[grid(1)] = buffer[buffer.size - 1 - tid]


@jit
def smooth(a, out):
    """Compute the weighted mean of each element and its neighbors, except at both ends.

    :param a: values to smooth.
    :param out: the results.
    """
    w = const.array_like(WEIGHTS)
    i = grid(1)
    if 0 < i < a.size - 1:
        out[i] = w[0] * a[i - 1] + w[1] * a[i] + w[2] * a[i + 1]


@jit
def vote(values, counts):
    """Count the positive values of each block.

    :param values: values, as many as threads.
    :param counts: number of positive values of each block.
    """
    positive = int(values[grid(1)] > 0)
    total = syncthreads_count(positive)
    if threadIdx.x == 0:
        counts[grid(1) // BLOCK] = total


@jit
def maths(x, out):
    """Compute ``sqrt(x) + exp(-x) + sin(x)``.

    :param x: the values, not negative.
    :param out: the results.
    """
    i = grid(1)
    if i < x.size:
        out[i] = math.sqrt(x[i]) + math.exp(-x[i]) + math.sin(x[i])


def _random(n: int, seed: int = 7) -> np.ndarray:
    """Create random data, the same at each call.

    :param n: number of values.
    :param seed: seed of the generator.
    :return: ``float32`` values between 0 and 1.
    """
    # RandomState rather than default_rng: available in every NumPy version.
    return np.random.RandomState(seed).random_sample(n).astype(np.float32)


def check_vector_add() -> None:
    """Global index ``grid(1)``, host ↔ device transfers."""
    a, b = _random(1000), _random(1000, seed=8)
    out = api.device_array(1000, np.float32)
    vector_add[(1000 + BLOCK - 1) // BLOCK, BLOCK](api.to_device(a), api.to_device(b), out)
    np.testing.assert_allclose(out.copy_to_host(), a + b, rtol=1e-6)


def check_grid_2d() -> None:
    """Two-dimensional grid and blocks."""
    out = api.device_array((20, 30), np.int32)
    grid_2d[(4, 3), (8, 8)](out)
    y, x = np.indices((20, 30))
    np.testing.assert_array_equal(out.copy_to_host(), y * 100 + x)


def check_shared_memory() -> None:
    """Shared memory and ``syncthreads`` (tree reduction)."""
    a = _random(4 * BLOCK)
    partial = api.device_array(4, np.float32)
    block_sum[4, BLOCK](api.to_device(a), partial)
    np.testing.assert_allclose(partial.copy_to_host(), a.reshape(4, BLOCK).sum(axis=1),
                               rtol=1e-5)


def check_integer_atomics() -> None:
    """``atomic.add`` on integers (histogram)."""
    data = (np.arange(500) % BINS).astype(np.int32)
    hist = api.to_device(np.zeros(BINS, np.int32))
    histogram[2, BLOCK](api.to_device(data), hist)
    np.testing.assert_array_equal(hist.copy_to_host(), np.bincount(data, minlength=BINS))


def check_float_atomics() -> None:
    """``atomic.add`` on floats."""
    values = _random(300)
    total = api.to_device(np.zeros(1, np.float32))
    float_sum[(300 + BLOCK - 1) // BLOCK, BLOCK](api.to_device(values), total)
    np.testing.assert_allclose(total.copy_to_host()[0], values.sum(), rtol=1e-4)


def check_device_function() -> None:
    """Call of a ``@jit(device=True)`` function."""
    a = _random(200)
    out = api.device_array_like(a)
    device_call[(200 + BLOCK - 1) // BLOCK, BLOCK](api.to_device(a), out)
    np.testing.assert_allclose(out.copy_to_host(), a * a + 1, rtol=1e-6)


def check_dynamic_shared_memory() -> None:
    """Dynamic shared memory (4th launch parameter)."""
    a = np.arange(2 * BLOCK, dtype=np.float32)
    out = api.device_array_like(a)
    dynamic_reverse[2, BLOCK, 0, BLOCK * 4](api.to_device(a), out)
    np.testing.assert_array_equal(out.copy_to_host(), a.reshape(2, BLOCK)[:, ::-1].ravel())


def check_constant_memory() -> None:
    """Constant memory (``const.array_like``)."""
    a = _random(BLOCK)
    out = api.to_device(np.zeros(BLOCK, np.float32))
    smooth[1, BLOCK](api.to_device(a), out)
    expected = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
    np.testing.assert_allclose(out.copy_to_host()[1:-1], expected, rtol=1e-5)


def check_block_vote() -> None:
    """``syncthreads_count``: block barrier and vote."""
    values = np.where(np.arange(2 * BLOCK) % 3 == 0, 1.0, -1.0).astype(np.float32)
    counts = api.device_array(2, np.int32)
    vote[2, BLOCK](api.to_device(values), counts)
    expected = (values.reshape(2, BLOCK) > 0).sum(axis=1)
    np.testing.assert_array_equal(counts.copy_to_host(), expected)


def check_streams_and_events() -> None:
    """Streams, events and timing."""
    stream = api.stream()
    start, end = api.event(), api.event()
    a = api.to_device(np.ones(BLOCK, np.float32), stream=stream)
    out = api.device_array(BLOCK, np.float32)
    start.record(stream)
    vector_add[1, BLOCK, stream](a, a, out)
    end.record(stream)
    end.synchronize()
    assert isinstance(start.elapsed_time(end), float)
    np.testing.assert_array_equal(out.copy_to_host(), 2)


def check_math_functions() -> None:
    """Math functions (``math.sqrt``, ``exp``, ``sin``)."""
    x = _random(BLOCK) + 0.1
    out = api.device_array_like(x)
    maths[1, BLOCK](api.to_device(x), out)
    np.testing.assert_allclose(out.copy_to_host(), np.sqrt(x) + np.exp(-x) + np.sin(x),
                               rtol=1e-5)


#: Checks performed, in order.
CHECKS: Sequence[Callable[[], None]] = (
    check_vector_add, check_grid_2d, check_shared_memory, check_integer_atomics,
    check_float_atomics, check_device_function, check_dynamic_shared_memory,
    check_constant_memory, check_block_vote, check_streams_and_events, check_math_functions,
)


class CheckResult(ABC):
    """Result of a check."""

    name: str
    error: Optional[str]
    seconds: float

    @property
    @abstractmethod
    def ok(self) -> bool:
        """Did the check pass?"""


@dataclass(frozen=True)
class TimedCheck(CheckResult):
    """Result of a check, with the time it took."""

    name: str
    error: Optional[str]
    seconds: float

    @property
    def ok(self) -> bool:
        """True if there is no error."""
        return self.error is None


def _describe_failure(error: BaseException) -> str:
    """Describe the error of a check, without its traceback.

    :param error: the error.
    :return: its type and its message.
    """
    lines = traceback.format_exception_only(type(error), error)
    return "".join(lines).strip()


def run_checks(device: Device, checks: Sequence[Callable[[], None]] = CHECKS,
               out: Callable[[str], None] = print) -> List[CheckResult]:
    """Run checks on a device and print one line per check, with the error of those that fail.

    :param device: device to check.
    :param checks: the checks, in order; the first line of their docstring is their title.
    :param out: prints a text.
    :return: result of each check.
    """
    out(f"Self-test of {device.name} [{device.key}]")
    with api.device_scope(device):
        results = [_run_check(check, out) for check in checks]
    passed = sum(r.ok for r in results)
    out(f"{passed}/{len(results)} checks passed on {device.name}")
    return results


def _run_check(check: Callable[[], None], out: Callable[[str], None]) -> CheckResult:
    """Run a check and print its result.

    :param check: the check; the first line of its docstring is its title.
    :param out: prints a text.
    :return: its result.
    """
    title = (check.__doc__ or check.__name__).strip().splitlines()[0].replace("``", "")
    result = _timed(check, title)
    out(f"  [{'OK  ' if result.ok else 'FAIL'}] {title} ({result.seconds:.2f} s)")
    if result.error is not None:
        out("          " + result.error.replace("\n", "\n          "))
    return result


def _timed(check: Callable[[], None], title: str) -> CheckResult:
    """Run a check, and catch its error.

    :param check: the check.
    :param title: name of the check in the result.
    :return: its result, with its duration.
    """
    begin = time.perf_counter()
    try:
        check()
        error = None
    except Exception as failure:
        error = _describe_failure(failure)
    return TimedCheck(title, error, time.perf_counter() - begin)


def describe_environment() -> str:
    """Describe Python, NumPy, the system and the machine: to attach to any problem report.

    On an iPad, ``platform.machine()`` often gives the model (for instance "iPad16,3").

    :return: one line of text.
    """
    return (f"unigpu {__version__} — Python {platform.python_version()} "
            f"({sys.platform}, {platform.machine()}) — NumPy {np.__version__}")


def _devices(spec: Optional[str]) -> List[Device]:
    """Find the devices to check.

    :param spec: ``"all"``, a device as for :func:`select_device`, or ``None`` for the current
        one.
    :return: the devices.
    """
    if spec == "all":
        return api.list_devices()
    return [api.get_current_device() if spec is None else api.select_device(spec)]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Check the requested devices: entry point of ``python -m unigpu.selftest``.

    :param argv: arguments of the command (those of the process by default).
    :return: exit status: 0 if every check passes, 1 otherwise.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    spec = argv[0] if argv else None
    print(describe_environment())
    all_ok = True
    for device in _devices(spec):
        results = run_checks(device)
        all_ok = all_ok and all(r.ok for r in results)
    return 0 if all_ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
