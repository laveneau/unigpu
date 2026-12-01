"""Statements: assignments, loops, conditions, returns."""

import numpy as np
import pytest

from unigpu.compiler import types as T
from unigpu.errors import TranslationError

from .helpers import A, metal, opencl

N = 8


def k_loops(a, n):
    s = 0
    for i in range(n):
        s += a[i]
    for j in range(2, n, 2):
        a[j] = s
    for k in range(n, 0, -1):
        a[k - 1] = k
    for m in range(0, n, n // 4):
        a[m] = 0
    for z in range(a.shape[0] * 2):
        pass
    while s > 0:
        s -= 1
        if s == 3:
            break
        if s == 5:
            continue


def test_range_loops():
    src = opencl(k_loops, A(), T.INT64)
    assert "long i;" in src and "int z;" in src
    assert "for (i = 0L; i < n; i++) {" in src
    assert "for (j = 2L; j < n; j += 2L) {" in src
    assert "for (k = n; k > 0L; k += (-1L)) {" in src
    assert "for (m = 0L; ((n >> 2) > 0) ? (m < n) : (m > n); m += (n >> 2)) {" in src
    assert "int _ug_stop = a__shape0 * 2;" in src
    assert "for (z = 0; z < _ug_stop; z++) {" in src
    assert "while (s > 0.0f) {" in src and "break;" in src and "continue;" in src


def k_reassigned_bound(a, n):
    for i in range(n):
        n = n - 1
        a[i] = n


def test_loop_bound_evaluated_once():
    src = opencl(k_reassigned_bound, A(), T.INT32)
    assert "int _ug_stop = n;" in src and "for (i = 0; i < _ug_stop; i++) {" in src


def k_if_chain(a):
    if a[0] > 0:
        a[0] = 1
    elif a[0] < 0:
        a[0] = -1
    elif a[0] == 0:
        a[0] = 0
    else:
        a[0] = 2


def test_elif_chain():
    src = opencl(k_if_chain, A(T.INT32))
    assert "} else if (a[0] < 0) {" in src and "} else if (a[0] == 0) {" in src
    assert "} else {" in src


def k_assignments(a, b):
    x = y = a[0]
    p, q = a.shape[0], 3
    p, q = q, p
    a[0] += 1
    a[1] -= 2.5
    a[2] *= b[0]
    a[3] /= 2
    acc: np.float32 = 0
    acc += x * y
    b[0] = acc + p + q
    c = b[1]
    c = c + 1
    b[1] = c


def test_assignments():
    src = opencl(k_assignments, A(T.FLOAT32), A(T.FLOAT32))
    assert "x = a[0];" in src and "y = a[0];" in src
    assert "int _ug_t = q;" in src
    assert "a[0] += 1.0f;" in src and "a[1] -= 2.5f;" in src and "a[2] *= b[0];" in src
    assert "a[3] /= 2.0f;" in src
    assert "float acc;" in src and "acc += x * y;" in src


def k_int_aug_division(a):
    i = 7
    i /= 2
    a[0] = i


def test_augmented_true_division_changes_the_type():
    src = opencl(k_int_aug_division, A(T.FLOAT64))
    assert "double i;" in src and "i = 7.0;" in src and "i /= 2.0;" in src


def k_late_definition(a):
    for k in range(3):
        if k > 0:
            a[k] = previous  # noqa: F821 - defined at the previous iteration
        previous = a[k]  # noqa: F841


def test_variable_defined_later_in_a_loop():
    assert "a[k] = previous;" in opencl(k_late_definition, A())


def k_really_undefined(a):
    a[0] = ghost  # noqa: F821 - deliberate error
    if a[0] > 10:
        ghost = 1  # noqa: F841


def test_variable_used_before_definition():
    with pytest.raises(TranslationError, match="before being defined"):
        opencl(k_really_undefined, A())


def k_device_return(x):
    if x > 0:
        return x
    return 0


def k_bare_return_after_value(x):
    if x > 0:
        return x
    return


@pytest.mark.parametrize("source, message", [
    ("def k(a):\n    return a[0]\n", "does not return a value"),
    ("def k(a):\n    for i in [1, 2]:\n        a[i] = 0\n", "range"),
    ("def k(a):\n    for i in range(2):\n        pass\n    else:\n        pass\n", "for ... else"),
    ("def k(a):\n    while a[0]:\n        pass\n    else:\n        pass\n", "while ... else"),
    ("def k(a):\n    for i, j in range(2):\n        pass\n", "plain name"),
    ("def k(a):\n    for a in range(2):\n        pass\n", "array"),
    ("def k(a, n):\n    for n in range(2):\n        pass\n", "parameter"),
    ("def k(a):\n    while x < 3:\n        x = 1\n", "before being defined"),
    ("def k(a):\n    for i in range(1, 2, 3, 4):\n        pass\n", "1 to 3"),
    ("def k(a):\n    for i in range(0, 4, 0):\n        pass\n", "zero"),
    ("def k(a):\n    try:\n        pass\n    except Exception:\n        pass\n", "Try"),
    ("def k(a):\n    a.x = 1\n", "target"),
    ("def k(a):\n    x, y = a[0]\n", "not a tuple"),
    ("def k(a):\n    x, y = 1, 2, 3\n", "targets"),
    ("def k(a):\n    x = a.shape\n", "tuple"),
    ("def k(a):\n    x = range\n", "cannot be assigned"),
    ("def k(a):\n    a[0] += a\n", "scalar"),
    ("def k(a):\n    a.shape[0] += 1\n", "cannot be modified"),
    ("def k(a):\n    x: list = 1\n", "element type"),
    ("def k(a):\n    a[0]: int = 1\n", "annotation"),
])
def test_unsupported_statements(make_kernel, source, message):
    kernel = make_kernel(source)
    argtypes = [A()] + [T.INT32] * (kernel.__code__.co_argcount - 1)
    with pytest.raises(TranslationError, match=message):
        opencl(kernel, *argtypes)


def k_tuple_target(a):
    a[0], a[1] = a[1], a[0]


def test_swap_through_temporaries():
    src = opencl(k_tuple_target, A())
    assert "float _ug_t = a[1];" in src and "a[0] = _ug_t;" in src


def k_docstring(a):
    """Ignored docstring."""
    a[0] = 1


def test_docstrings_are_ignored():
    assert "Ignored docstring" not in opencl(k_docstring, A())


def k_metal_scalars(a, n, flag):
    n = n + 1
    if flag:
        a[0] = n


def test_metal_scalars_are_copied():
    src = metal(k_metal_scalars, A(), T.INT32, T.BOOL)
    assert "constant int& _ug_p_n [[buffer(2)]]" in src and "int n = _ug_p_n;" in src
    assert "bool flag = (_ug_p_flag != 0);" in src and "n = n + 1;" in src


def k_attribute_augassign(a):
    a.shape += 1


def test_augmented_assignment_on_an_attribute():
    with pytest.raises(TranslationError, match="augmented assignment"):
        opencl(k_attribute_augassign, A())


def k_matmul_variable(a):
    x = a[0]
    x @= a[1]


def k_matmul_element(a):
    a[0] @= a[1]


def k_matmul_arrays(a):
    a @= a


@pytest.mark.parametrize("translate", [opencl, metal])
@pytest.mark.parametrize("kernel", [k_matmul_variable, k_matmul_element, k_matmul_arrays])
def test_augmented_matrix_product(kernel, translate):
    with pytest.raises(TranslationError, match=r"unsupported operator \(@: matrix product\)"):
        translate(kernel, A())
