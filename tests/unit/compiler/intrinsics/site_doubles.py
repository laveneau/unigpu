"""Doubles of the unit tests of the primitives: a call site, its context and its
expressions, all mocked."""

import ast

from unigpu.compiler.context import FunctionContext, PassState
from unigpu.compiler.dialects.atomics import AtomicSyntax
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.dialects.warps import WarpSyntax
from unigpu.compiler.intrinsics.registry import CallSite
from unigpu.compiler.naming import UniqueNames
from unigpu.compiler.translators import Expressions
from unigpu.errors import TranslationError

from ...mocks import mock_of
from ..value_doubles import FLOAT64


def dialect():
    """Dialect spelling its literals ``value:type`` and its casts ``(type)code``."""
    spelling = mock_of(Dialect, atomics=mock_of(AtomicSyntax), warps=mock_of(WarpSyntax),
                       supports_printf=True)
    spelling.literal.side_effect = lambda value, ty: f"{value}:{ty}"
    spelling.cast.side_effect = lambda code, ty: f"({ty}){code}"
    return spelling


def context(**attributes):
    """Context converting ``code`` to ``ty`` as ``ty(code)`` (unless it has that type)."""
    attributes = {"dialect": dialect(), "default_float": FLOAT64,
                  "state": mock_of(PassState, binding_hint=None, names=mock_of(UniqueNames),
                                   uses_dynamic_shared=False, uses_sync_counter=False,
                                   uses_warps=False),
                  **attributes}
    ctx = mock_of(FunctionContext, **attributes)
    ctx.coerce.side_effect = lambda expr, ty: expr.code if expr.ty == ty else f"{ty}({expr.code})"
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    return ctx


def site(text, values=(), ctx=None):
    """Call ``text`` (``f(a, b, k=c)``), its positional arguments being ``values``."""
    node = ast.parse(text, mode="eval").body
    call = mock_of(CallSite, node=node, name=ast.unparse(node.func), ctx=ctx or context(),
                   expressions=mock_of(Expressions), args=tuple(node.args))
    call.keyword_args.return_value = {k.arg: k.value for k in node.keywords}
    call.error.side_effect = lambda message: TranslationError(message)
    call.value.side_effect = lambda index: values[index]
    call.scalar.side_effect = lambda index: values[index]
    call.scalars.return_value = tuple(values)
    return call
