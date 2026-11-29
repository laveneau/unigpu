"""Arrays whose accesses by a kernel are checked (unit: for the arrays, the state of the memory
is mocked)."""

import numbers

import numpy as np
import pytest

from unigpu.backends.sim.checked import CheckedArray, MemoryState, NumberedMemory, checked

from ..mocks import mock_of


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
def memory():
    return mock_of(MemoryState)


@pytest.fixture
def matrix(memory):
    return checked(np.arange(6).reshape(2, 3), memory)


def test_a_checked_array_is_a_view(memory):
    data = np.zeros(3)
    view = checked(data, memory)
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


def test_each_change_of_the_memory_gives_it_a_new_number():
    memory = NumberedMemory()
    numbers = [memory.version]
    for _ in range(3):
        memory.changed()
        numbers.append(memory.version)
    assert isinstance(memory, MemoryState) and len(set(numbers)) == 4
    assert memory.version == numbers[-1]


def test_a_write_that_changes_a_value_changes_the_memory(matrix, memory):
    matrix[1, 2] = 7
    memory.changed.assert_called_once_with()


def test_a_read_or_a_write_of_the_same_value_does_not_change_the_memory(matrix, memory):
    matrix[1, 2] = matrix[1, 2]
    memory.changed.assert_not_called()


@pytest.mark.parametrize("old, new, changes", [(0.0, -0.0, 1), (np.nan, np.nan, 0)])
def test_the_values_are_compared_bit_by_bit(memory, old, new, changes):
    checked(np.array([old]), memory)[0] = new
    assert memory.changed.call_count == changes


def test_a_refused_write_does_not_change_the_memory(matrix, memory):
    with pytest.raises(IndexError):
        matrix[5, 5] = 1
    memory.changed.assert_not_called()


def test_a_view_of_a_checked_array_changes_the_same_memory(matrix, memory):
    matrix.reshape(6)[4] = 9
    memory.changed.assert_called_once_with()


def test_a_write_by_numpy_changes_the_memory(matrix, memory):
    numpy_function("def f(array):\n    array[0] = 7")(matrix)
    memory.changed.assert_called_once_with()
