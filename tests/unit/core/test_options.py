"""Compilation options of ``@jit``."""

import pytest

from unigpu.core.options import JitSettings


def test_the_options_are_those_given_to_the_decorator():
    options = JitSettings.from_kwargs({"fastmath": True, "link": ["a.cu"]})
    assert options.fastmath and options.link == ("a.cu",)


def test_only_the_options_changed_are_passed_on():
    assert JitSettings.from_kwargs({"fastmath": True, "link": ["a.cu"]}).changed() == \
        {"fastmath": True, "link": ("a.cu",)}
    assert JitSettings().changed() == {}


def test_an_unknown_option_is_refused():
    with pytest.raises(TypeError, match="unknown"):
        JitSettings.from_kwargs({"turbo": True})
