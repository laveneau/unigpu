"""The result of a check of the self-test alone."""

from unigpu.selftest import CheckResult, TimedCheck

from .mocks import realizes


def test_a_check_passes_without_error():
    assert realizes(TimedCheck, CheckResult)
    assert TimedCheck("vector addition", None, 0.1).ok
    assert not TimedCheck("vector addition", "AssertionError", 0.1).ok
