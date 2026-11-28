"""Test doubles of the Metal backend: the messages to Objective-C objects."""

from unigpu.backends.metal import driver as metal_driver

from ..mocks import patched


def patched_messages(monkeypatch):
    """``objc_send`` and ``objc_property`` call the method of the selector, as PyObjC does."""
    def send(obj, selector):
        return getattr(obj, selector)()
    patched(monkeypatch, metal_driver, "objc_send", side_effect=send)
    patched(monkeypatch, metal_driver, "objc_property", side_effect=send)
