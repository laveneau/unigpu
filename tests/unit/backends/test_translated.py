"""Foundation of the translated backends: argument binding and the driver alone."""

import gc
import weakref
from unittest import mock

import numpy as np
import pytest

from unigpu.backends.translated import (BoundArgument, BoundLaunch, KernelLaunch,
                                        TranslatingDriver, bind_arguments)
from unigpu.backends.translation import BuiltProgram, KernelTranslation
from unigpu.compiler.interface import DriverSlot, SlotKind, TranslatedProgram
from unigpu.core.device import Device
from unigpu.core.driver import KernelSpec
from unigpu.core.launch import LaunchConfig
from unigpu.core.streams import Stream

from ..mocks import mock_of, realization_of, realizes


def test_bind_arguments():
    slots = [DriverSlot(SlotKind.BUFFER, 0, 0), DriverSlot(SlotKind.SHAPE, 1, 0, 1),
             DriverSlot(SlotKind.SCALAR, 2, 1, dtype=np.dtype(np.int32)),
             DriverSlot(SlotKind.DYNAMIC_SHARED, 3), DriverSlot(SlotKind.DYNAMIC_SHARED_SIZE, 4)]

    class Array:
        shape = (3, 7)
        buffer = "buffer"

    bound = bind_arguments(slots, [Array(), True], sharedmem=64)
    assert [b.value for b in bound] == ["buffer", 7, 1, 64, 64]
    assert isinstance(bound[1].value, np.int32) and isinstance(bound[2].value, np.int32)
    assert isinstance(bound[0], BoundArgument)


class TestTranslatingDriver:
    """Unit: the device, the translation, the kernel and the streams are mocked."""

    @pytest.fixture
    def translation(self):
        return mock_of(KernelTranslation)

    @pytest.fixture
    def stream(self):
        return mock_of(Stream)

    @pytest.fixture
    def unit(self, translation, stream):
        return realization_of(TranslatingDriver, mock_of(Device), translation,
                              properties={"default_stream": stream})

    @pytest.fixture
    def kernel(self):
        return mock_of(KernelSpec, options="options")

    def test_inspect_gives_the_source_of_the_translation(self, unit, translation, kernel):
        translation.source.return_value = "source"
        assert unit.inspect(kernel, ["args"]) == "source"
        translation.source.assert_called_once_with(kernel, ["args"])

    def test_launch_enqueues_the_compiled_program_on_the_stream(
            self, unit, translation, stream, kernel):
        compiled = BuiltProgram(mock_of(TranslatedProgram, slots=()), "handle")
        translation.compiled.return_value = compiled
        config = mock_of(LaunchConfig, stream=0, sharedmem=0)
        unit.launch(kernel, config, ["args"])
        translation.compiled.assert_called_once_with(kernel, ["args"], mock.ANY)
        unit._enqueue.assert_called_once_with(BoundLaunch(compiled, config, []), stream)

    def test_the_driver_builds_the_programs_with_the_options_of_the_kernel(
            self, unit, translation, kernel):
        translation.compiled.return_value = BuiltProgram(
            mock_of(TranslatedProgram, slots=()), "handle")
        unit.launch(kernel, mock_of(LaunchConfig, stream=0, sharedmem=0), [])
        build = translation.compiled.call_args.args[2]
        unit._build.return_value = "built"
        assert build("program") == "built"
        unit._build.assert_called_once_with("program", "options")

    @pytest.fixture
    def busy(self, unit, stream):
        """A stream of the user that was given commands."""
        other = mock_of(Stream)
        unit.order_with_default_stream(other)
        stream.synchronize.reset_mock()
        return other

    def test_a_stream_of_the_user_waits_for_the_default_stream(self, unit, stream):
        other = mock_of(Stream)
        unit.order_with_default_stream(other)
        stream.synchronize.assert_called_once_with()
        other.synchronize.assert_not_called()

    def test_the_default_stream_waits_for_the_streams_given_commands(self, unit, stream, busy):
        unit.order_with_default_stream(stream)
        busy.synchronize.assert_called_once_with()
        stream.synchronize.assert_not_called()

    def test_synchronize_waits_for_the_default_stream_and_the_streams_given_commands(
            self, unit, stream, busy):
        unit.synchronize()
        busy.synchronize.assert_called_once_with()
        stream.synchronize.assert_called_once_with()

    def test_a_stream_given_commands_is_kept_until_waited_for(self, unit):
        """The user may drop it before its commands complete (``kernel[g, b, stream()]``)."""
        other = mock_of(Stream)
        unit.order_with_default_stream(other)
        kept = weakref.ref(other)
        del other
        gc.collect()
        assert kept() is not None

    def test_a_stream_waited_for_is_forgotten(self, unit, busy):
        unit.synchronize()
        unit.synchronize()
        busy.synchronize.assert_called_once_with()

    def test_a_stream_that_fails_leaves_the_others_to_wait_for(self, unit):
        failing, other = mock_of(Stream), mock_of(Stream)
        failing.synchronize.side_effect = KeyError("failure")
        unit.order_with_default_stream(failing)
        unit.order_with_default_stream(other)
        with pytest.raises(KeyError):
            unit.synchronize()
        unit.synchronize()
        other.synchronize.assert_called_with()
        failing.synchronize.assert_called_once_with()


def test_a_bound_launch_realizes_a_kernel_launch():
    assert realizes(BoundLaunch, KernelLaunch)
