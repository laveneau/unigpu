"""Expressions: name resolution, attributes, indexing, errors."""

import numpy as np
import pytest

import unigpu as gpu
from unigpu.compiler import types as T
from unigpu.errors import TranslationError

from .helpers import A, opencl

SCALE = np.float32(1.5)
BIG = 2 ** 40
MODULE_CONSTANT = 4


def k_names(a, out):
    m = gpu.local.array((2, 3), gpu.int32)
    out[0] = SCALE + BIG + MODULE_CONSTANT + a.shape[-1] + m.shape[1] + a.size
    out[1] = m.size + a.ndim + m[1, 2]


def test_constants_and_array_attributes():
    src = opencl(k_names, A(T.FLOAT32, 2), A(T.FLOAT64))
    assert "1099511627781.5f" in src  # global constants folded (strong float32)
    assert "(a__shape0 * a__shape1)" in src and "out[1] = (double)(8 + m[1 * 3 + 2]);" in src


@pytest.mark.parametrize("body, message", [
    ("a[0] = a[0.5]", "integer"),
    ("a[0] = None", "None"),
    ("a[0] = b'x'", "constant not supported"),
    ("a[0] = (a[0] + 1).real", "unsupported attribute"),
    ("a[0] = np.not_a_function", "unknown attribute"),
    ("a[0] = a.strides", "shape, size, ndim"),
    ("a[0] = a.shape[5]", "out of range"),
    ("a[0] = n[0]", "indexed"),
    ("a[0] = a[0] @ a[0]", "@"),
    ("a[0] = a[0] in a", "is, in"),
    ("a[0] = (a[0] + 1)(2)", "call"),
    ("a[0] = -a", "scalar"),
    ("t = gpu.local.array(2, len)", "element type"),
    ("t = gpu.local.array(2, a)", "element type"),
    ("a[0] = gpu.syncthreads()", "scalar"),
])
def test_expression_errors(make_kernel, body, message):
    source = f"import numpy as np\nimport unigpu as gpu\ndef k(a, n):\n    {body}\n"
    with pytest.raises(TranslationError, match=message):
        opencl(make_kernel(source), A(), T.INT32)


def k_python_types(a):
    i = gpu.local.array(1, int)
    f = gpu.local.array(1, float)
    b = gpu.local.array(1, bool)
    s = gpu.local.array(1, "f4")
    a[0] = i[0] + f[0] + b[0] + s[0]


def test_python_types_as_dtypes():
    src = opencl(k_python_types, A(T.FLOAT64))
    assert "long i[1];" in src and "double f[1];" in src and "uchar b[1];" in src
    assert "float s[1];" in src
