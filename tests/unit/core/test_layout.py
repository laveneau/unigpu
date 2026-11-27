"""Shape and type of the elements of a contiguous array."""

import numpy as np
import pytest

from unigpu.core.layout import ArrayLayout, CLayout

from ..mocks import realizes


def test_the_c_layout_realizes_the_layout():
    assert realizes(CLayout, ArrayLayout)


class TestCreation:
    @pytest.mark.parametrize("shape, expected", [
        (5, (5,)), (np.int64(3), (3,)), ((2, 3), (2, 3)), ((), ())])
    def test_the_shape_is_a_tuple_of_integers(self, shape, expected):
        layout = CLayout.create(shape, "float32")
        assert layout.shape == expected and layout.dtype == np.dtype(np.float32)

    def test_a_negative_dimension_is_refused(self):
        with pytest.raises(ValueError, match="negative"):
            CLayout.create((2, -1), np.int8)


class TestProperties:
    @pytest.mark.parametrize("shape, dtype", [
        ((2, 3), np.int16), ((4,), np.float64), ((), np.float32), ((2, 3, 4), np.complex64)])
    def test_they_are_those_of_numpy(self, shape, dtype):
        layout, model = CLayout.create(shape, dtype), np.empty(shape, dtype)
        assert (layout.ndim, layout.size, layout.itemsize, layout.nbytes, layout.strides) == \
            (model.ndim, model.size, model.itemsize, model.nbytes, model.strides)

    def test_an_empty_array_keeps_the_strides_of_its_shape(self):
        assert CLayout.create((2, 0, 3), np.int8).strides == (0, 3, 1)


class TestReshaped:
    @pytest.mark.parametrize("shape, expected", [
        ((3, -1), (3, 4)), ((2, 6), (2, 6)), ((-1,), (12,)), (12, (12,))])
    def test_keeps_the_elements(self, shape, expected):
        reshaped = CLayout.create(12, np.int32).reshaped(shape)
        assert reshaped == CLayout(expected, np.dtype(np.int32))

    @pytest.mark.parametrize("shape, message", [
        ((-1, -1), "only one"), ((5, -1), "cannot reshape"), ((0, -1), "cannot reshape"),
        ((5,), "cannot reshape")])
    def test_refuses_impossible_shapes(self, shape, message):
        with pytest.raises(ValueError, match=message):
            CLayout.create(12, np.int32).reshaped(shape)


class TestViewedAs:
    @pytest.mark.parametrize("shape, dtype, expected", [
        ((2, 4), np.int8, (2, 16)), ((2, 4), np.float64, (2, 2)), ((), np.int16, (2,))])
    def test_the_last_dimension_adapts(self, shape, dtype, expected):
        viewed = CLayout.create(shape, np.float32).viewed_as(dtype)
        assert viewed == CLayout(expected, np.dtype(dtype))

    def test_refuses_a_type_that_does_not_divide_the_last_dimension(self):
        with pytest.raises(ValueError, match="not compatible"):
            CLayout.create(3, np.float32).viewed_as(np.float64)
