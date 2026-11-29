"""Arrays whose accesses by a kernel are checked."""

import numbers

import numpy as np
import pytest

from unigpu.backends.sim.checked import CheckedArray, checked


@numbers.Integral.register
class Two:
    """Integral number which is neither of Python nor of NumPy."""

    def __index__(self):
        return 2

    def __ge__(self, other):
        return other <= 2

    def __lt__(self, other):
        return other > 2


@pytest.fixture
def matrix():
    return checked(np.arange(6).reshape(2, 3))


def test_a_checked_array_is_a_view():
    data = np.zeros(3)
    view = checked(data)
    view[1] = 5
    assert isinstance(view, CheckedArray) and data[1] == 5


def test_a_kernel_reads_an_element_by_its_indices(matrix):
    assert matrix[1, 2] == 5 and matrix[np.int64(0), 1] == 1


def test_an_index_may_be_any_integral_number(matrix):
    assert matrix[0, Two()] == 2


@pytest.mark.parametrize("index", [1, (0, slice(None)), (True, 0), (0, 1.0)])
def test_a_kernel_gives_one_integer_per_dimension(matrix, index):
    with pytest.raises(IndexError, match="exactly 2 integer index"):
        matrix[index]


@pytest.mark.parametrize("index, message", [
    ((2, 0), "index 2 out of bounds for axis 0"),
    ((0, -1), r"index -1 out of bounds for axis 1 \(size 3"),
])
def test_a_kernel_stays_in_bounds(matrix, index, message):
    with pytest.raises(IndexError, match=message):
        matrix[index] = 0


def numpy_function(source):
    """Function of the source ``source`` (``def f(array): ...``), as if it were of NumPy."""
    namespace = {"__name__": "numpy.double"}
    exec(source, namespace)
    return namespace["f"]


def test_numpy_keeps_free_access(matrix):
    numpy_function("def f(array):\n    array[0] = 7")(matrix)
    assert numpy_function("def f(array):\n    return array[1]")(matrix).tolist() == [3, 4, 5]
    assert matrix.view(np.ndarray)[0].tolist() == [7, 7, 7]
