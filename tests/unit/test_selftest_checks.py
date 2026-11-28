"""The checks of the self-test: what they launch and how they judge the result (unit: the
public functions, the device arrays, the streams, the events and the kernels are mocked)."""

from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest

from unigpu import api as public
from unigpu import selftest
from unigpu.core.memory import DeviceArray
from unigpu.core.streams import Event, Stream

from .mocks import mock_of


class Memory:
    """Device memory of the test: device arrays are mocks whose contents it keeps."""

    def __init__(self):
        self.contents = {}

    def array(self, host):
        array = mock_of(DeviceArray)
        self.contents[id(array)] = np.array(host)
        array.copy_to_host.side_effect = lambda: self[array].copy()
        return array

    def __getitem__(self, array):
        return self.contents[id(array)]

    def write(self, array, values):
        self[array][...] = values


@pytest.fixture
def memory():
    return Memory()


@pytest.fixture
def api(monkeypatch, memory):
    api = create_autospec(public)
    api.to_device.side_effect = lambda host, stream=0: memory.array(host)
    api.device_array.side_effect = lambda shape, dtype: memory.array(np.zeros(shape, dtype))
    api.device_array_like.side_effect = lambda host: memory.array(np.zeros_like(host))
    monkeypatch.setattr(selftest, "api", api)
    return api


def kernel(monkeypatch, name):
    """The kernel ``name``, mocked: ``kernel[config](...)`` calls its launcher."""
    mocked = MagicMock()
    monkeypatch.setattr(selftest, name, mocked)
    return mocked


def smoothed(memory, a, out):
    host = memory[a]
    memory[out][1:-1] = 0.25 * host[:-2] + 0.5 * host[1:-1] + 0.25 * host[2:]


CHECKS = [
    (selftest.check_vector_add, "_vector_add", (16, 64),
     lambda m, a, b, out: m.write(out, m[a] + m[b])),
    (selftest.check_grid_2d, "_grid_2d", ((4, 3), (8, 8)),
     lambda m, out: m.write(out, np.add.outer(np.arange(20) * 100, np.arange(30)))),
    (selftest.check_shared_memory, "_block_sum", (4, 64),
     lambda m, a, partial: m.write(partial, m[a].reshape(4, 64).sum(axis=1))),
    (selftest.check_integer_atomics, "_histogram", (2, 64),
     lambda m, data, hist: m.write(hist, np.bincount(m[data], minlength=8))),
    (selftest.check_float_atomics, "_float_sum", (5, 64),
     lambda m, values, total: m.write(total, [m[values].sum()])),
    (selftest.check_device_function, "_device_call", (4, 64),
     lambda m, a, out: m.write(out, m[a] * m[a] + 1)),
    (selftest.check_dynamic_shared_memory, "_dynamic_reverse", (2, 64, 0, 256),
     lambda m, a, out: m.write(out, m[a].reshape(2, 64)[:, ::-1].ravel())),
    (selftest.check_constant_memory, "_smooth", (1, 64), smoothed),
    (selftest.check_block_vote, "_vote", (2, 64),
     lambda m, values, counts: m.write(counts, (m[values].reshape(2, 64) > 0).sum(axis=1))),
    (selftest.check_math_functions, "_maths", (1, 64),
     lambda m, x, out: m.write(out, np.sqrt(m[x]) + np.exp(-m[x]) + np.sin(m[x]))),
]


@pytest.mark.parametrize("check, name, config, effect", CHECKS)
def test_a_check_passes_if_the_kernel_computes_the_expected_result(monkeypatch, api, memory,
                                                                   check, name, config, effect):
    launched = kernel(monkeypatch, name)
    launched.__getitem__.return_value.side_effect = lambda *args: effect(memory, *args)
    check()
    launched.__getitem__.assert_called_once_with(config)


@pytest.mark.parametrize("check, name, config, effect", CHECKS)
def test_a_check_fails_if_the_kernel_computes_nothing(monkeypatch, api, check, name, config,
                                                      effect):
    kernel(monkeypatch, name)
    with pytest.raises(AssertionError):
        check()


@pytest.fixture
def stream(api):
    stream = mock_of(Stream)
    api.stream.return_value = stream
    return stream


@pytest.fixture
def events(api):
    start, end = mock_of(Event), mock_of(Event)
    start.elapsed_time.return_value = 0.5
    api.event.side_effect = [start, end]
    return start, end


@pytest.fixture
def doubling(monkeypatch, memory):
    launched = kernel(monkeypatch, "_vector_add")
    launched.__getitem__.return_value.side_effect = \
        lambda a, b, out: memory.write(out, memory[a] + memory[b])
    return launched


def test_the_kernel_is_timed_by_events_on_a_stream(api, stream, events, doubling):
    selftest.check_streams_and_events()
    start, end = events
    assert api.to_device.call_args.kwargs == {"stream": stream}
    doubling.__getitem__.assert_called_once_with((1, 64, stream))
    start.record.assert_called_once_with(stream)
    end.record.assert_called_once_with(stream)
    end.synchronize.assert_called_once_with()
    start.elapsed_time.assert_called_once_with(end)


def test_the_events_must_give_a_duration(api, stream, events, doubling):
    events[0].elapsed_time.return_value = None
    with pytest.raises(AssertionError):
        selftest.check_streams_and_events()


def test_the_stream_must_compute_the_result(monkeypatch, api, stream, events):
    kernel(monkeypatch, "_vector_add")
    with pytest.raises(AssertionError):
        selftest.check_streams_and_events()
