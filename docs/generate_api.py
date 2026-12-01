"""Generate ``docs/api.md`` from the docstrings of the package (the docs follow the code).

    python docs/generate_api.py
"""

import inspect
import numbers
import re
import sys
from abc import ABC
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unigpu

SECTIONS = {
    "Kernel language (to use inside a kernel)": [
        "threadIdx", "blockIdx", "blockDim", "gridDim", "grid", "gridsize", "syncthreads",
        "syncthreads_count", "syncthreads_and", "syncthreads_or", "syncwarp", "warpsize",
        "laneid", "shared", "local", "const", "atomic"],
    "Compilation": ["jit", "Kernel", "ConfiguredKernel", "DeviceFunction", "translate"],
    "Memory": ["to_device", "device_array", "device_array_like", "DeviceArray",
               "synchronize"],
    "Streams and events": ["stream", "default_stream", "event", "event_elapsed_time",
                           "Stream", "Event"],
    "Platforms and devices": ["get_platforms", "list_devices", "select_device",
                              "get_current_device", "gpus", "device_scope", "detect",
                              "is_available", "close", "Platform", "Device", "DeviceInfo",
                              "DeviceType"],
    "Errors": ["UnigpuError", "DeviceNotFoundError", "KernelContextError", "LaunchError",
               "DeviceMemoryError", "TranslationError", "CompilationError",
               "DivergentBarrierError", "DeadlockError", "UnigpuPerformanceWarning"],
}


#: Beginning of a field of a docstring, and its Markdown equivalent.
FIELDS = ((re.compile(r"^:(?:param|ivar) (\w+):"), r"`\1`:"),
          (re.compile(r"^:return:"), "Returns:"),
          (re.compile(r"^:raises (\w+):"), r"Raises `\1`:"))


def _sections(obj) -> list:
    """Split the docstring of an object.

    :param obj: object to document.
    :return: the text, then each field (``:param``, ``:return``...).
    """
    return re.split(r"^(?=:\w)", inspect.getdoc(obj) or "", flags=re.MULTILINE)


def summary(obj) -> str:
    """Read the docstring of an object.

    :param obj: object to document.
    :return: its text, without its fields.
    """
    return _sections(obj)[0].strip()


def fields(obj) -> list:
    """Read the fields of the docstring of an object.

    :param obj: object to document.
    :return: items of a Markdown list: the parameters, the value and the errors.
    """
    return [f"* {_markdown(' '.join(field.split()))}" for field in _sections(obj)[1:]]


def _markdown(field: str) -> str:
    """Convert a field to Markdown.

    :param field: field, on a single line.
    :return: the same text, whose beginning is easier to read.
    """
    for beginning, markdown in FIELDS:
        field = beginning.sub(markdown, field)
    return field


def signature(name: str, obj) -> str:
    """Signature without type annotations: ``grid(ndim)``, ``to_device(obj, stream=0)``."""
    try:
        parameters = inspect.signature(obj).parameters.values()
    except (TypeError, ValueError):
        return name
    shown = [_format_parameter(p) for p in parameters if p.name != "self"]
    return f"{name}({', '.join(shown)})"


def _format_parameter(parameter: inspect.Parameter) -> str:
    """Parameter without annotation, with a readable default value (``np.float64``...)."""
    default = parameter.default
    if default is inspect.Parameter.empty:
        return str(parameter.replace(annotation=inspect.Parameter.empty))
    if isinstance(default, type):
        prefix = "np." if default.__module__ == "numpy" else ""
        text = prefix + default.__name__
    elif hasattr(default, "name") and hasattr(type(default), "__members__"):
        text = f"{type(default).__name__}.{default.name}"
    else:
        text = repr(default)
    return f"{parameter.name}={text}"


def is_interface(cls) -> bool:
    """Is ``cls`` an interface of unigpu (obtained from unigpu, never constructed)?"""
    return cls.__module__.startswith("unigpu") and (inspect.isabstract(cls)
                                                    or ABC in cls.__bases__)


def interface_of(cls):
    """The contract of ``cls``: the first interface it derives from (or ``cls``)."""
    return next((base for base in cls.__mro__ if is_interface(base)), cls)


def public_members(cls):
    for name, member in vars(cls).items():
        if name.startswith("_") or not (callable(member) or isinstance(member, property)):
            continue
        yield name, member


def document(name: str, obj) -> list:
    lines = []
    if inspect.isclass(obj):
        # an abstract class is obtained from unigpu, never constructed: no signature
        lines.append(f"### `{name if is_interface(obj) else signature(name, obj)}`\n")
        lines.append(summary(obj) + "\n")
        lines += [*fields(obj), ""] if fields(obj) else []
        for member_name, member in public_members(obj):
            target = member.fget if isinstance(member, property) else member
            label = member_name if isinstance(member, property) else signature(member_name,
                                                                                target)
            text = summary(target).split("\n\n")[0].replace("\n", " ")
            lines.append(f"* `{label}` — {text}" if text else f"* `{label}`")
            lines += [f"    {field}" for field in fields(target)]
        lines.append("")
    elif callable(obj):
        lines.append(f"### `{signature(name, obj)}`\n")
        lines.append(summary(obj) + "\n")
        lines += [*fields(obj), ""] if fields(obj) else []
    elif isinstance(obj, numbers.Integral):  # its members are those of any integer
        lines.append(f"### `{name}`\n")
        lines.append(summary(obj) + "\n")
    else:
        lines.append(f"### `{name}`\n")
        lines.append(summary(interface_of(type(obj))) + "\n")
        members = [n for n in dir(obj) if not n.startswith("_")]
        if members:
            lines.append("Members: " + ", ".join(f"`{name}.{m}`" for m in members) + "\n")
    return lines


def main() -> None:
    lines = ["# unigpu API reference", "",
             "*Document generated by `docs/generate_api.py` from the docstrings.*", ""]
    for title, names in SECTIONS.items():
        lines += [f"## {title}", ""]
        for name in names:
            lines += document(name, getattr(unigpu, name))
    output = Path(__file__).with_name("api.md")
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"{output} written")


if __name__ == "__main__":
    main()
