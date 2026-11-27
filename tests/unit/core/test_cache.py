"""Cache of compiled kernels: the interface and its realization by weak references."""

import gc
import inspect

from unigpu.core.cache import CompilationCache, WeakCompilationCache


class Owner:
    """A kernel: entries are attached to it."""


def test_the_cache_is_an_interface():
    assert inspect.isabstract(CompilationCache)
    assert issubclass(WeakCompilationCache, CompilationCache)


def test_a_result_is_compiled_once_per_owner_and_key():
    cache, owner, calls = WeakCompilationCache(), Owner(), []
    first = cache.get_or_compile(owner, "k", lambda: calls.append(1) or "compiled")
    second = cache.get_or_compile(owner, "k", lambda: calls.append(2) or "other")
    assert first == second == "compiled" and calls == [1] and len(cache) == 1


def test_keys_and_owners_are_independent():
    cache, first, second = WeakCompilationCache(), Owner(), Owner()
    cache.get_or_compile(first, "a", lambda: 1)
    cache.get_or_compile(first, "b", lambda: 2)
    assert cache.get_or_compile(second, "a", lambda: 3) == 3 and len(cache) == 3


def test_entries_disappear_with_their_owner():
    cache, owner = WeakCompilationCache(), Owner()
    cache.get_or_compile(owner, "k", lambda: "compiled")
    del owner
    gc.collect()
    assert len(cache) == 0
