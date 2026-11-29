"""clang check of the syntax of the generated OpenCL C and Metal code.

The OpenCL C code is compiled with ``clang -x cl -cl-std=CL1.2 -target spir64`` (CL3.0 for
the kernels that use the warps, which are the subgroups of OpenCL). The Metal
code is compiled as C++17 with a stand-in ``<metal_stdlib>`` header
(``tests/fakes/metal_include``): the ``[[...]]`` attributes are removed, the
rest (types, qualifiers, atomics, ``as_type``...) is checked. This validates
the Metal backend without a Mac.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

import unigpu as gpu

from .kernels import TRANSLATION_CASES

CLANG = shutil.which("clang")
CLANGXX = shutil.which("clang++")
METAL_INCLUDE = Path(__file__).parent.parent / "fakes" / "metal_include"
ATTRIBUTE = re.compile(r"\s*\[\[[^\]]*\]\]")


def _compile(command, source: str, suffix: str, tmp_path: Path) -> None:
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    result = subprocess.run([*command, str(path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"{result.stderr}\n--- source ---\n{source}"


@pytest.mark.skipif(CLANG is None, reason="clang missing")
@pytest.mark.parametrize("name", sorted(TRANSLATION_CASES))
def test_opencl_c_compiles(name, tmp_path):
    kernel, args = TRANSLATION_CASES[name]
    source = gpu.translate(kernel, *args, target="opencl")
    standard = "CL3.0" if "sub_group" in source else "CL1.2"
    # A fixed target: the OpenCL extensions that clang accepts (cl_khr_fp64,
    # cl_khr_fp16...) depend on it; SPIR accepts all of them, on any host.
    _compile([CLANG, "-x", "cl", f"-cl-std={standard}", "-target", "spir64", "-fsyntax-only",
              "-Werror", "-Wno-unused-variable", "-Xclang", "-finclude-default-header"],
             source, ".cl", tmp_path)


@pytest.mark.skipif(CLANGXX is None, reason="clang++ missing")
@pytest.mark.parametrize("name", sorted(TRANSLATION_CASES))
def test_metal_compiles_against_a_stub_header(name, tmp_path):
    kernel, args = TRANSLATION_CASES[name]
    source = ATTRIBUTE.sub("", gpu.translate(kernel, *args, target="metal"))
    _compile([CLANGXX, "-x", "c++", "-std=c++17", "-fsyntax-only", f"-I{METAL_INCLUDE}"],
             source, ".cpp", tmp_path)


def test_every_test_kernel_is_checked():
    from . import kernels
    defined = {n for n, v in vars(kernels).items()
               if isinstance(v, gpu.Kernel) and n != "print_values"}
    assert defined == set(TRANSLATION_CASES)
