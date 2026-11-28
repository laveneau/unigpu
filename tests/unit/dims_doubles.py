"""Test double of the dimension triples: a mock of :class:`Dim3` that answers as the triple
it stands for (axes, size, iteration, indexing, equality by value)."""

from unigpu.core.dims import Dim3

from .mocks import mock_of


def dims(x=1, y=1, z=1):
    """Mock of the triple ``(x, y, z)``."""
    axes = (x, y, z)
    triple = mock_of(Dim3, x=x, y=y, z=z, size=x * y * z)
    triple.__iter__.side_effect = lambda: iter(axes)
    triple.__getitem__.side_effect = axes.__getitem__
    triple.__len__.return_value = 3
    triple.__eq__.side_effect = lambda other: tuple(other) == axes
    triple.__ne__.side_effect = lambda other: tuple(other) != axes
    triple.__hash__.return_value = hash(axes)
    return triple
