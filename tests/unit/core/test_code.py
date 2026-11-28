"""Inspection of the bytecode of kernels (unit: the device functions are realizations of
their interface, whose methods are mocks; the kernels are only read, never run)."""

import unigpu as gpu
from unigpu.core.code import code_names, loaded_names, names_with_callees, nested_codes, referenced
from unigpu.dispatcher import DeviceFunction

from ..mocks import realization_of


def device_function(py_func):
    """Device function of the Python function ``py_func``."""
    function = realization_of(DeviceFunction)
    function.py_func = py_func
    return function


def _ping(x):
    return pong(x)


def _pong(x):
    print(x)
    return ping(x)


ping, pong = device_function(_ping), device_function(_pong)


def test_code_names_include_attributes_and_nested_code():
    def kernel(a):
        a[0] = sum(v for v in gpu.threadIdx.x)

    assert len(list(nested_codes(kernel))) == 2  # the generator has its own code
    assert {"gpu", "threadIdx", "x", "sum"} <= code_names(kernel)


def test_loaded_names_are_the_globals_and_closure_variables_read():
    offset = 3

    def kernel(a):
        a[0] = gpu.threadIdx.x + offset

    assert loaded_names(kernel) == {"gpu", "offset"}


def test_names_with_callees_follow_each_device_function_once():
    def kernel(a):
        a[0] = ping(1)

    names = names_with_callees(kernel)  # ping and pong call each other
    assert {"ping", "pong", "print"} <= names


def test_device_functions_of_a_closure_are_followed_too():
    def show(x):
        print(x)

    report = device_function(show)

    def kernel(a):
        report(a[0])

    assert "print" in names_with_callees(kernel)


def test_referenced_reads_closures_then_globals():
    def kernel(a):
        a[0] = later + ping(1)

    assert referenced(kernel, "ping") is ping
    assert referenced(kernel, "later") is None  # not assigned yet
    assert referenced(kernel, "missing") is None
    later = 1  # assigned after the definition of kernel
