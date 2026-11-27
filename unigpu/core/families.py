"""Type parameters of the interfaces: each backend realizes a family of types.

A backend's buffers only accept its own streams, its events are only recorded
in its own streams, its devices belong to its own platforms. The interfaces
are generic over these types so that a realization receives the types of its
family, never the abstract ones (Liskov substitution, checked by mypy)::

    class OpenCLBuffer(Buffer[OpenCLStream]):
        def write(self, data, stream: OpenCLStream) -> None: ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:  # pragma: no cover
    from .device import Platform
    from .driver import StreamManager
    from .memory import Buffer
    from .streams import Event, Stream

#: Platform of a backend's devices.
PlatformT = TypeVar("PlatformT", bound="Platform")
#: Stream of a backend.
StreamT = TypeVar("StreamT", bound="Stream[Any]")
#: Buffer of a backend.
BufferT = TypeVar("BufferT", bound="Buffer[Any]")
#: Event of a backend.
EventT = TypeVar("EventT", bound="Event[Any, Any]")
#: Stream manager (driver) that creates a backend's streams and events.
StreamManagerT = TypeVar("StreamManagerT", bound="StreamManager[Any, Any]")
