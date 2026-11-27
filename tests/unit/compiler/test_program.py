"""Assembly of the program: device functions, constants, helper functions, errors."""

import numpy as np
import pytest

import unigpu as gpu
from unigpu.compiler import translate, types as T
from unigpu.compiler.dialects import OpenCLDialect
from unigpu.compiler.interface import SlotKind
from unigpu.compiler.source import FunctionSource
from unigpu.errors import TranslationError

from .helpers import A, metal, opencl, program

UNUSED = np.ones(3)
USED = np.ones(2, np.float32)


@gpu.jit(device=True)
def leaf(x):
    return x // 3


@gpu.jit(device=True)
def middle(x, arr):
    arr[0] = leaf(x)
    return leaf(x + 1)


@gpu.jit(device=True)
def no_return(arr):
    arr[1] = gpu.threadIdx.x
    return


def k_calls(a, out):
    c = gpu.const.array_like(USED)
    out[0] = middle(a[0], out) + middle(a[1], out) + c[0]
    out[1] = middle(np.int64(2), out)
    no_return(out)


def test_device_functions_are_specialized_and_ordered():
    src = opencl(k_calls, A(T.INT32), A(T.INT32))
    assert src.index("int leaf(int x)") < src.index("int middle(int x") < \
        src.index("__kernel void k_calls")
    assert "long leaf_2(long x)" in src and "long middle_2(long x" in src
    assert src.count("int _ug_floordiv_int(") == 1
    assert "_ug_const_c[2]" in src and "UNUSED" not in src
    assert "void no_return(__global int* arr, int arr__shape0) {" in src


def test_metal_device_functions_receive_the_geometry():
    src = metal(k_calls, A(T.INT32), A(T.INT32))
    assert "void no_return(device int* arr, int arr__shape0, uint3 _ug_tid" in src
    assert "no_return(out, out__shape0, _ug_tid, _ug_bid, _ug_bdim, _ug_gdim);" in src


@gpu.jit(device=True)
def recursive(n):
    if n <= 1:
        return 1
    return n * recursive(n - 1)


def k_recursive(a):
    a[0] = recursive(5)


def test_recursion_is_rejected_where_the_function_calls_itself():
    with pytest.raises(TranslationError, match="recursive") as error:
        opencl(k_recursive, A(T.INT32))
    assert "in recursive()" in str(error.value.location)


@gpu.jit
def a_kernel(a):
    a[0] = 1


@gpu.jit(device=True)
def keyword_device(x):
    return x


def k_calls_kernel(a):
    a_kernel(a)


def k_keyword_device(a):
    a[0] = keyword_device(x=1)


def k_device_with_tuple(a):
    a[0] = keyword_device(a.shape)


@pytest.mark.parametrize("kernel, message", [
    (k_calls_kernel, "a kernel cannot call another"),
    (k_keyword_device, "keyword arguments"),
    (k_device_with_tuple, "unsupported argument"),
])
def test_call_errors(kernel, message):
    with pytest.raises(TranslationError, match=message):
        opencl(kernel, A(T.INT32))


@gpu.jit(device=True)
def inconsistent(x):
    if x > 0:
        return x
    return


def k_inconsistent(a):
    a[0] = inconsistent(a[0])


def test_inconsistent_returns():
    with pytest.raises(TranslationError, match="without a value"):
        opencl(k_inconsistent, A(T.INT32))


def k_float64(a):
    a[0] = 1


def test_float64_arguments_are_rejected_without_double_support():
    with pytest.raises(TranslationError, match="float64"):
        opencl(k_float64, A(T.FLOAT64), fp64=False)


def k_matrix(m):
    m[0, 0] = 1


def test_kernel_slots():
    prog = program(k_matrix, A(T.INT16, 2))
    assert [s.kind for s in prog.slots] == [SlotKind.BUFFER, SlotKind.SHAPE, SlotKind.SHAPE]
    assert [s.dim for s in prog.slots] == [0, 0, 1]
    assert prog.kernel_name == "k_matrix" and str(prog) == prog.source
    assert prog.argtypes == (A(T.INT16, 2),)


def test_argument_count_must_match():
    with pytest.raises(TranslationError, match="expects 1 argument"):
        translate(k_float64, [A(), T.INT32], OpenCLDialect())


def k_reserved_names(int, double):
    int[0] = double


def test_reserved_names_are_renamed():
    src = opencl(k_reserved_names, A(), T.FLOAT32)
    assert "__global float* int_" in src and "int_[0] = double_;" in src


def test_function_source_errors():
    with pytest.raises(TranslationError, match="not found"):
        FunctionSource(len)
    lambda_kernel = lambda a: a
    with pytest.raises(TranslationError, match="plain Python function"):
        FunctionSource(lambda_kernel)

    def with_defaults(a, b=1):
        pass

    with pytest.raises(TranslationError, match="positional"):
        FunctionSource(with_defaults)


def test_function_source_environment():
    captured = 42

    def closure(a):
        a[0] = captured

    source = FunctionSource(closure)
    assert source.lookup("captured") == 42 and source.lookup("len") is len
    assert FunctionSource.is_missing(source.lookup("nothing_here"))
    assert source.param_names == ("a",) and source.locate(None) is None
    assert "a[0] = 42" in opencl(closure, A(T.INT32))


def k_inference_loop(a):
    x = 0
    for i in range(3):
        x = x + 0.5
    a[0] = x


def test_types_are_inferred_over_several_passes():
    src = opencl(k_inference_loop, A())
    assert "double x;" in src and "x = 0.0;" in src


@gpu.jit(device=True)
def mixed_returns(x):
    if x > 0:
        return 1
    return 2.5


def k_mixed_returns(a):
    a[0] = mixed_returns(a[0])


def test_return_types_are_unified():
    src = opencl(k_mixed_returns, A(T.INT32))
    assert "double mixed_returns(int x)" in src and "return 1.0;" in src
