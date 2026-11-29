"""Test doubles of the unit tests of the statement visitors and of the translation of the
functions."""

import ast
from contextlib import contextmanager

from unigpu.compiler.context import FunctionContext, PassState
from unigpu.compiler.dialects.base import Dialect
from unigpu.compiler.naming import UniqueNames
from unigpu.compiler.scope import Scope
from unigpu.compiler.source import FunctionSource
from unigpu.compiler.translators import Expressions, Statements
from unigpu.compiler.writer import CodeWriter
from unigpu.errors import TranslationError

from ..mocks import mock_of
from .value_doubles import INT32, expression


def context(log, **attributes):
    """Mocked context; its writer records its calls in ``log``; coercions are written
    ``type(code)``, unless the type does not change."""
    attributes = {"invariant_names": frozenset(), **attributes}
    ctx = mock_of(FunctionContext, writer=writer(log), scope=mock_of(Scope),
                  source=mock_of(FunctionSource),
                  state=mock_of(PassState, loop_depth=0, binding_hint=None),
                  dialect=mock_of(Dialect), **attributes)
    ctx.error.side_effect = lambda message, node=None: TranslationError(message)
    ctx.coerce.side_effect = lambda expr, ty: expr.code if expr.ty == ty else f"{ty}({expr.code})"
    ctx.dialect.ctype.side_effect = str
    ctx.temporary.side_effect = lambda prefix="_ug_t": f"{prefix}0"
    return ctx


def pass_state(assigned=(), changed=False):
    """Mock of the state of a pass, whose lists and sets are real."""
    return mock_of(PassState, writer=mock_of(CodeWriter), declarations=[], helpers=[],
                   callees=[], names=mock_of(UniqueNames), changed=changed,
                   assigned=set(assigned), loop_depth=0, uses_dynamic_shared=False,
                   uses_sync_counter=False, uses_warps=False)


def writer(log):
    """Mocked writer recording the calls ``(method, argument)`` in ``log``."""
    mock = mock_of(CodeWriter)
    mock.line.side_effect = lambda text: log.append(("line", text))
    mock.open.side_effect = lambda header="": log.append(("open", header))
    mock.reopen.side_effect = lambda header: log.append(("reopen", header))
    mock.close.side_effect = lambda: log.append(("close", None))

    @contextmanager
    def block(header):
        log.append(("block", header))
        yield
        log.append(("end", header))

    mock.block.side_effect = block
    return mock


def statements(log, values=None):
    """Mocked statements: a body is recorded in ``log`` as ``("body", its source)``; an
    expression is the ``int32`` of its source, or its value in ``values``."""
    values = values or {}
    translator = mock_of(Statements, expressions=mock_of(Expressions))
    translator.body.side_effect = lambda body: log.append(("body", source(body)))
    translator.loop.side_effect = lambda header, body: log.append(("loop", header, source(body)))
    expressions = translator.expressions

    def value(node, what=""):
        return values.get(ast.unparse(node), expression(f"({ast.unparse(node)})", INT32))

    for method in (expressions.value, expressions.scalar, expressions.integer):
        method.side_effect = value
    return translator


def source(body):
    return "; ".join(ast.unparse(statement) for statement in body)


def statement(text):
    return ast.parse(text).body[0]
