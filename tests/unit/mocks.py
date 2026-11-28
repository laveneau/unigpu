"""Test doubles of the unit tests, built from the interfaces they stand for.

A unit test tests one class against its contract: every collaborator is a
mock of its interface, whose answers the test sets. ``create_autospec``
refuses a method that the interface does not declare, or a call with the
wrong arguments: a test cannot pass against a collaborator that does not exist.
"""

import functools
import inspect
from unittest.mock import create_autospec


def realizes(cls, interface):
    """Is ``cls`` derived from ``interface`` (an abstract class or a ``Protocol``)?"""
    return interface in cls.__mro__


def declared(interface, name):
    """Is ``name`` a method, a property or an annotated attribute of ``interface``?"""
    return hasattr(interface, name) or any(
        name in _annotations(cls) for cls in interface.__mro__)


def _annotations(cls):
    """Annotations of ``cls`` itself, not evaluated (they may name types that are
    only imported for the type checkers, under ``TYPE_CHECKING``)."""
    if hasattr(inspect, "get_annotations"):  # Python 3.10+
        return inspect.get_annotations(cls)
    return vars(cls).get("__annotations__", {})


def mock_of(interface, **attributes):
    """Mock of an instance of ``interface``, with its data attributes set to ``attributes``.

    :raises AttributeError: for an attribute that ``interface`` does not declare.
    """
    mock = create_autospec(interface, instance=True)
    for name, value in attributes.items():
        if not declared(interface, name):
            raise AttributeError(f"{interface.__name__} declares no attribute {name!r}")
        setattr(mock, name, value)
    return mock


def patched(monkeypatch, module, name, **configuration):
    """Replace the function or class ``name`` of ``module`` by a mock with its signature,
    configured by ``configuration`` (``return_value``, ``side_effect``...): the unit under
    test calls it instead of the real one."""
    mock = create_autospec(getattr(module, name), **configuration)
    monkeypatch.setattr(module, name, mock)
    return mock


def function_of(protocol):
    """Mock of a function that realizes the callable ``protocol`` (its ``__call__``
    without ``self``)."""
    signature = inspect.signature(protocol.__call__)
    parameters = list(signature.parameters.values())[1:]

    def function(*args, **kwargs):
        """Stand-in with the signature of the protocol."""

    function.__signature__ = signature.replace(parameters=parameters)
    return create_autospec(function)


def realization_of(base, *args, properties=None, **kwargs):
    """Instance of the abstract class ``base``, its abstract methods replaced by mocks.

    Tests the concrete behaviour of ``base`` (template methods...) alone. Each
    abstract method becomes a mock with the same signature (``obj.method``);
    each abstract property returns its value in ``properties``.
    """
    properties = properties or {}
    namespace = {}
    methods = []
    for name in base.__abstractmethods__:
        member = getattr(base, name)
        if isinstance(member, property):
            if name not in properties:
                raise TypeError(f"give the value of the property {name!r}")
            namespace[name] = property(lambda self, value=properties[name]: value)
        else:
            namespace[name] = _placeholder(member)
            methods.append(name)
    instance = type(f"Mocked{base.__name__}", (base,), namespace)(*args, **kwargs)
    for name in methods:
        setattr(instance, name, create_autospec(getattr(instance, name)))
    return instance


def _placeholder(method):
    """Concrete method with the signature of the abstract ``method``."""
    @functools.wraps(method)
    def placeholder(*args, **kwargs):
        raise AssertionError(f"{method.__name__}() called before being mocked")

    placeholder.__isabstractmethod__ = False
    return placeholder
