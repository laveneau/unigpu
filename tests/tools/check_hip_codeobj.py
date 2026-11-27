"""Compile to AMD GPU code objects, with numba-hip's real compiler, every kernel of the project.

The HIP counterpart of ``check_cuda_ptx.py``, on the same kernels: those of
the functional tests, of the self-test and of the examples (and of their
benchmarks), found by running them on the simulator.

Needs no GPU, but Linux x86-64 with ROCm installed (HIP headers, HIPRTC,
COMGR) and numba-hip (``pip install -e ".[hip]"``). Each kernel is first
rewritten by ``KernelRebinder`` (unigpu → numba.hip), exactly as during a
real launch, then, for each target architecture:

1. numba-hip compiles it to LLVM bitcode, linked with its HIP device library;
2. COMGR compiles this bitcode to a code object (LLVM's AMDGPU backend).

Kernels using a feature that numba-hip lacks (``HIP_LIMITATIONS``: atomics
on arrays, dynamic shared memory, ``print()``, ``float16``) are refused by unigpu before
compilation, as on a real GPU: they are reported under ``refused``. Writes a
JSON report on standard output::

    {"architectures": [...], "compiled": [...], "refused": {name: reason},
     "failed": {name: error}}

or ``{"unavailable": reason}`` if numba-hip cannot be used.

    python tests/tools/check_hip_codeobj.py                  # default architectures
    python tests/tools/check_hip_codeobj.py gfx90a gfx1100   # chosen architectures
    python tests/tools/check_hip_codeobj.py --strict         # exit code 1 on failure (CI)
"""

import argparse
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
# same kernels as the PTX check (also puts the project and the examples on sys.path)
from check_cuda_ptx import collect, compile_options, strict_status

#: Default targets: CDNA2 (MI210, MI250), CDNA3 (MI300), RDNA3 (RX 7900), RDNA4 (RX 9070).
ARCHITECTURES = ("gfx90a", "gfx942", "gfx1100", "gfx1201")


def _trivial(a):
    a[0] = 1


def aim_at(target):
    """Make numba-hip compile for ``target["arch"]`` instead of asking the GPU.

    numba-hip reads the architecture of the current device when none is
    given: for the kernels launched through a dispatcher, for the device
    functions (compiled while typing a kernel) and when linking.
    """
    import numba.hip.codegen  # noqa: F401 (loads the submodules patched below)

    def current_device():
        return SimpleNamespace(amdgpu_arch=target["arch"])

    for name in ("numba.hip.api", "numba.hip.compiler", "numba.hip.dispatcher"):
        sys.modules[name].get_current_device = current_device
    sys.modules["numba.hip.codegen"]._get_amdgpu_arch = lambda arch: arch or target["arch"]


def code_object(hip, comgrutils, function, signature, arch, options):
    """Compile ``function`` to an AMD GPU code object for ``arch``.

    These are the steps of ``HIPCodeLibrary.get_codeobj``, which numba-hip runs
    at the first launch of a kernel.

    :raises RuntimeError: if COMGR refuses the bitcode (with its log).
    """
    bitcode, _ = hip.compile_llvm_ir(function, signature, amdgpu_arch=arch, to_bc=True,
                                     ir_as_str=False, **options)
    codeobj, _log, _diagnostic = comgrutils.compile_bc(
        bitcode, isa_name=f"amdgcn-amd-amdhsa--{arch}", logging=True)
    if codeobj is None or len(codeobj) == 0:
        raise RuntimeError(f"COMGR produced no code object for {arch}")


def one_line(error):
    lines = traceback.format_exception_only(type(error), error)
    return " ".join(line.strip() for line in lines)[:800]


def check(architectures):
    """Report of the compilation of every kernel for ``architectures``."""
    target = {"arch": architectures[0]}
    try:
        from numba import hip
        from numba.hip.util import comgrutils

        aim_at(target)
        code_object(hip, comgrutils, _trivial, "void(float32[:])", target["arch"], {})
    except Exception as error:
        return {"unavailable": one_line(error)}
    from unigpu.backends.numba_backend import HIP_LIMITATIONS, KernelRebinder
    from unigpu.errors import CompilationError

    failures = {}
    cases = collect(failures)
    report = {"architectures": list(architectures), "compiled": [], "refused": {},
              "failed": failures}
    accepted = {}
    for name, (kernel, signature) in sorted(cases.items()):
        try:
            HIP_LIMITATIONS.check(kernel)
            accepted[name] = (kernel, signature)
        except CompilationError as error:
            report["refused"][name] = str(error)
    compiled = set(accepted)
    for arch in architectures:
        target["arch"] = arch
        # a rebinder per architecture: its device functions are compiled for one target
        rebinder = KernelRebinder(hip)
        for name, (kernel, signature) in accepted.items():
            try:
                function = rebinder.rebind(kernel.py_func)
                options = compile_options(kernel, hip.compile_llvm_ir)
                for declared in kernel.raw_signatures or (signature,):
                    code_object(hip, comgrutils, function, declared, arch, options)
            except Exception as error:
                report["failed"][f"{name} [{arch}]"] = one_line(error)
                compiled.discard(name)
    report["compiled"] = sorted(compiled)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("architectures", nargs="*", default=list(ARCHITECTURES),
                        help=f"AMD GPU architectures (default: {' '.join(ARCHITECTURES)})")
    parser.add_argument("--strict", action="store_true",
                        help="exit code 1 if numba-hip is unavailable or a kernel fails")
    options = parser.parse_args(argv)
    report = check(options.architectures)
    print(json.dumps(report))
    return strict_status(report) if options.strict else 0


if __name__ == "__main__":
    sys.exit(main())
