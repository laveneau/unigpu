"""Compile to PTX, with numba-cuda's real compiler, every kernel of the project.

numba's simulator does not check types, and the unigpu simulator does not
know numba: a kernel can work on both and still be refused by the real
compiler. This script covers the kernels of the functional tests, of the
self-test and of the examples (and of their benchmarks). The latter are
found by running them on the simulator and recording each launch.

Needs no GPU: only numba-cuda and NVVM (``pip install -e ".[cuda]"``, or
``.[cuda13]`` for CUDA 13).
Each kernel is first rewritten by ``KernelRebinder`` (unigpu → numba.cuda),
exactly as during a real launch, then compiled for its declared signatures
or, without them, for the types of the arguments of the launch. Writes a
JSON report on standard output: ``{"compiled": [...], "failed": {name: error}}``.

    NUMBA_ENABLE_CUDASIM=0 python tests/tools/check_cuda_ptx.py [--strict]

``--strict`` (CI): exit code 1 if numba-cuda is unavailable or a kernel fails.
"""

import argparse
import contextlib
import inspect
import io
import json
import os
import runpy
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(EXAMPLES)]
os.environ["NUMBA_ENABLE_CUDASIM"] = "0"

#: Target architecture (that of a T4 GPU, as on Google Colab).
COMPUTE_CAPABILITY = (7, 5)


def _trivial(a):
    a[0] = 1


def numba_type(value):
    """numba type of a launch argument, as the CUDA driver passes it to numba."""
    import numba

    from unigpu.core.memory import DeviceArray

    if isinstance(value, DeviceArray):  # typed view of a contiguous numba array
        return numba.types.Array(numba.from_dtype(value.dtype), value.ndim, "C")
    return numba.typeof(value)


def case_name(kernel, signature):
    function = kernel.py_func
    return f"{function.__module__}.{function.__qualname__}({', '.join(map(str, signature))})"


@contextlib.contextmanager
def recorded_launches(cases):
    """Record in ``cases`` each kernel launched on the simulator, with its argument types."""
    from unigpu.backends.sim.driver import SimDriver

    original = SimDriver.launch

    def launch(self, kernel, config, args):
        signature = tuple(numba_type(a) for a in args)
        cases.setdefault(case_name(kernel, signature), (kernel, signature))
        original(self, kernel, config, args)

    SimDriver.launch = launch
    try:
        yield
    finally:
        SimDriver.launch = original


def run_quietly(run, failures, name):
    """Run ``run()`` without its output; an exception is reported as a failure."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            run()
    except BaseException as error:  # SystemExit included (sys.exit of the examples)
        if not (isinstance(error, SystemExit) and error.code in (0, None)):
            failures[name] = f"{type(error).__name__}: {error}"


def collect(failures):
    """Kernels to compile: ``{name: (kernel, signature)}``."""
    import numba

    from functional.kernels import TRANSLATION_CASES
    from unigpu import selftest

    cases = {}
    for kernel, args in TRANSLATION_CASES.values():
        signature = tuple(numba.typeof(a) for a in args)
        cases[case_name(kernel, signature)] = (kernel, signature)
    argv = sys.argv  # the examples read their arguments there
    try:
        with recorded_launches(cases):
            run_quietly(lambda: selftest.main(["sim"]), failures, "selftest")
            for path in sorted(EXAMPLES.glob("[0-9][0-9]_*.py")):
                sys.argv = [str(path), "sim"]
                run_quietly(lambda p=path: runpy.run_path(str(p), run_name="__main__"),
                            failures, f"run {path.name}")
            sys.argv = [str(EXAMPLES / "benchmarks.py"), "sim", "--quick"]
            run_quietly(lambda: runpy.run_path(sys.argv[0], run_name="__main__"),
                        failures, "run benchmarks.py")
    finally:
        sys.argv = argv
    return cases


def compile_options(kernel, compile_ptx):
    """The jit options that ``compile_ptx`` also accepts (``fastmath``, ``debug``...)."""
    accepted = inspect.signature(compile_ptx).parameters
    return {k: v for k, v in kernel.options.changed().items() if k in accepted}


def strict_status(report) -> int:
    """With ``--strict`` (CI): summary on standard error, 1 if unavailable or a failure."""
    if "unavailable" in report:
        print(f"compiler unavailable: {report['unavailable']}", file=sys.stderr)
        return 1
    refused = f", {len(report['refused'])} refused" if "refused" in report else ""
    print(f"{len(report['compiled'])} kernels compiled{refused}, "
          f"{len(report['failed'])} failures", file=sys.stderr)
    for name, error in report["failed"].items():
        print(f"FAILED {name}: {error}", file=sys.stderr)
    return 1 if report["failed"] else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strict", action="store_true",
                        help="exit code 1 if numba-cuda is unavailable or a kernel fails")
    strict = parser.parse_args(argv).strict
    report = check()
    print(json.dumps(report))
    return strict_status(report) if strict else 0


def check():
    """Report of the compilation of every kernel to PTX."""
    try:
        from numba import cuda
        from numba.cuda import dispatcher

        cuda.compile_ptx(_trivial, "void(float32[:])", cc=COMPUTE_CAPABILITY)
    except Exception as error:
        return {"unavailable": f"{type(error).__name__}: {error}"}
    # Device functions are compiled for the current GPU: without one, for the target.
    dispatcher.get_current_device = lambda: SimpleNamespace(
        compute_capability=COMPUTE_CAPABILITY)
    from unigpu.backends.numba_backend import KernelRebinder

    failures = {}
    cases = collect(failures)
    rebinder = KernelRebinder(cuda)
    report = {"compiled": [], "failed": failures}
    for name, (kernel, signature) in sorted(cases.items()):
        try:
            function = rebinder.rebind(kernel.py_func)
            options = compile_options(kernel, cuda.compile_ptx)
            for declared in kernel.raw_signatures or (signature,):
                cuda.compile_ptx(function, declared, cc=COMPUTE_CAPABILITY, **options)
            report["compiled"].append(name)
        except Exception as error:
            lines = traceback.format_exception_only(type(error), error)
            report["failed"][name] = " ".join(line.strip() for line in lines)[:800]
    return report


if __name__ == "__main__":
    sys.exit(main())
