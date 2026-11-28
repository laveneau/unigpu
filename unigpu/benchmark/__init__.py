"""Benchmarks: duration of a computation by data size, on each device.

A :class:`Case` describes an experiment: the arrays of a given size, the
launch of the kernel(s), the retrieval of the result, and the same
computation written with NumPy. :func:`run` measures this case for the sizes
of a :class:`Plan`, on the current device, and checks each result. For each size:

* the duration of the **kernel** alone, measured with events (like
  ``cudaEventElapsedTime``), after a first launch that compiles it;
* the duration of the **transfers**: sending the arrays, then fetching the result;
* the duration of the same computation with **NumPy**, on the CPU;

hence the speedup, with or without the transfers, and the memory throughput
(GB/s) or the compute rate (GFLOP/s). :func:`format_table` shows the
measurements as a table, :func:`plot` as a chart (with matplotlib), and
:func:`compare` measures a case on several devices. ::

    from unigpu import benchmark
    results = benchmark.run(case, plan=benchmark.Plan(sizes=[2 ** k for k in range(10, 25, 2)]))
    print(benchmark.format_table(results))
    benchmark.plot(results)
"""

from .cases import Case, Measurement, close_enough, fetch_last, format_count
from .charts import plot
from .measures import BenchmarkWarning, Plan, compare, run
from .tables import format_table, summarize

__all__ = ["BenchmarkWarning", "Case", "Measurement", "Plan", "close_enough", "compare",
           "fetch_last", "format_count", "format_table", "plot", "run", "summarize"]
