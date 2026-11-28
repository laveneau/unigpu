"""Measurements shown as a table, and their summary (unit: the measurements, their grouping
and the guard against null durations are mocked)."""

import re

import pytest

from unigpu.benchmark import tables
from unigpu.benchmark.cases import Measurement
from unigpu.benchmark.tables import format_table, summarize

from .mocks import mock_of, patched

TITLES = ["size", "kernel (ms)", "transfers (ms)", "NumPy (ms)", "speedup", "with transfers",
          "throughput", "result"]


def measurement(**changes):
    values = {"case": "cas", "device": "GPU", "size": 1024, "label": "1,024", "kernel_ms": 2.0,
              "transfer_ms": 6.0, "numpy_ms": 4.0, "total_ms": 8.0, "speedup": 2.0,
              "speedup_with_transfers": 0.5, "rate": None, "correct": True}
    values.update(changes)
    return mock_of(Measurement, **values)


def grouping(monkeypatch, *groups):
    """The grouping of the measurements gives ``groups``."""
    return patched(monkeypatch, tables, "grouped", return_value=list(groups))


@pytest.fixture(autouse=True)
def positive(monkeypatch):
    return patched(monkeypatch, tables, "positive", side_effect=lambda ms: ms or 1.0)


def cells(line):
    """The cells of a line of the table, right-aligned and separated by two spaces."""
    return re.split(r"\s{2,}", line.strip())


@pytest.fixture
def row(monkeypatch):
    def row(**changes):
        rows = [measurement(**changes)]
        grouping(monkeypatch, (("cas", "GPU"), rows))
        (block,) = format_table(rows).split("\n\n")
        return dict(zip(TITLES, cells(block.splitlines()[2])))
    return row


def test_the_table_has_a_block_per_case_and_device(monkeypatch):
    rows = [measurement(), measurement(label="2,048"), measurement(device="Simulator"),
            measurement(case="other")]
    grouped = grouping(monkeypatch, (("cas", "GPU"), rows[:2]), (("cas", "Simulator"), rows[2:3]),
                       (("other", "GPU"), rows[3:]))
    blocks = [block.splitlines() for block in format_table(rows).split("\n\n")]
    assert [block[0] for block in blocks] == ["cas — GPU", "cas — Simulator", "other — GPU"]
    assert [len(block) for block in blocks] == [4, 3, 3]
    assert all(cells(block[1]) == TITLES for block in blocks)
    measurements, key = grouped.call_args.args
    assert measurements == rows and key(rows[2]) == ("cas", "Simulator")


def test_the_columns_are_right_aligned(monkeypatch):
    rows = [measurement(), measurement(label="1,048,576")]
    grouping(monkeypatch, (("cas", "GPU"), rows))
    _, header, *lines = format_table(rows).splitlines()
    assert len({len(line) for line in [header, *lines]}) == 1
    assert header.startswith("     size") and lines[0].startswith("    1,024")


def test_a_row_shows_the_measurements_of_a_size(row):
    assert row() == {"size": "1,024", "kernel (ms)": "2.00", "transfers (ms)": "6.00",
                     "NumPy (ms)": "4.00", "speedup": "×2.0", "with transfers": "×0.5",
                     "throughput": "—", "result": "correct"}


@pytest.mark.parametrize("value, text", [(123.4, "123"), (12.34, "12.3"), (1.234, "1.23"),
                                         (0.1234, "0.123")])
def test_the_durations_keep_three_significant_digits(row, value, text):
    durations = row(kernel_ms=value, transfer_ms=value, numpy_ms=value)
    assert [durations[t] for t in TITLES[1:4]] == [text] * 3


@pytest.mark.parametrize("value, text", [(123.4, "×123"), (2.34, "×2.3"), (0.0123, "×0.012"),
                                         (0.00001, "<×0.0001")])
def test_the_speedups_are_factors(row, value, text):
    speedups = row(speedup=value, speedup_with_transfers=value)
    assert (speedups["speedup"], speedups["with transfers"]) == (text, text)


@pytest.mark.parametrize("value, text", [(0.00001, "<0.001 GB/s"), (0.0123, "0.012 GB/s"),
                                         (2.34, "2.3 GB/s"), (123.4, "123 GB/s")])
def test_the_throughput_is_a_rate(row, value, text):
    assert row(rate=(value, "GB/s"))["throughput"] == text


def test_a_wrong_result_is_shown(row):
    assert row(correct=False)["result"] == "WRONG"


def test_the_summary_has_a_sentence_per_device(monkeypatch, positive):
    rows = [measurement(size=2, label="2", speedup=4.0, speedup_with_transfers=1.0,
                        transfer_ms=1.0, total_ms=2.0),
            measurement(size=1, label="1", speedup=0.125, speedup_with_transfers=0.1),
            measurement(device="Simulator", speedup=0.01, speedup_with_transfers=0.001,
                        transfer_ms=0.0, total_ms=0.0, correct=False)]
    grouped = grouping(monkeypatch, ("GPU", rows[:2]), ("Simulator", rows[2:]))
    assert summarize(rows).splitlines() == [
        "GPU: maximum kernel speedup ×4.0 (size 2); the kernel beats NumPy from size 2; "
        "transfers included, from 2; transfers take 50% of the time for 2.",
        "Simulator: maximum kernel speedup ×0.01 (size 1,024); the kernel never beats NumPy "
        "here; transfers included, never; transfers take 0% of the time for 1,024; "
        "WRONG RESULT for 1,024."]
    assert grouped.call_args.args[1](rows[2]) == "Simulator"
    assert [c.args for c in positive.call_args_list] == [(2.0,), (0.0,)]
