"""Contract of the rewriters of syntax trees: what the rebuilding of a function may expect of
every rewriting (Liskov substitution), checked on each realization. The source of the rewritten
function is mocked."""

import ast
import copy
import textwrap

from unigpu import lang
from unigpu.backends.numba_backend.rebinding import NamespaceRewriter
from unigpu.backends.sim.cooperative import BarrierRewriter
from unigpu.backends.sim.loops import KeptLoops, LoopRewriter
from unigpu.compiler.source import FunctionSource, TreeRewriter

from unit.mocks import mock_of, realizes

KEPT = """
def kernel(a, x):
    a[0] = len(a) + x
"""


def tree(text):
    return ast.parse(textwrap.dedent(text))


class RewriterContract:
    """What every rewriter guarantees; a realization gives a rewriter and a function that it
    rewrites, on line 3."""

    realization: type
    rewritten: str

    def rewriter(self):
        raise NotImplementedError

    def test_it_is_a_tree_rewriter(self):
        assert realizes(self.realization, TreeRewriter)
        assert isinstance(self.rewriter(), self.realization)

    def test_a_tree_without_anything_to_rewrite_is_kept(self):
        original = tree(KEPT)
        assert ast.dump(self.rewriter().visit(copy.deepcopy(original))) == ast.dump(original)

    def test_a_rewritten_tree_compiles_and_keeps_its_lines(self):
        original = tree(self.rewritten)
        result = self.rewriter().visit(copy.deepcopy(original))
        assert ast.dump(result) != ast.dump(original)
        compile(ast.fix_missing_locations(result), "<rewritten>", "exec")
        assert result.body[0].body[0].lineno == 3
        assert all(node.lineno == 3 for node in ast.walk(result.body[0].body[0])
                   if isinstance(node, ast.expr))


class TestBarrierRewriter(RewriterContract):
    realization = BarrierRewriter
    rewritten = """
    def kernel(a, x):
        syncthreads()
    """

    def rewriter(self):
        known = {"len": len, "syncthreads": lang.syncthreads}
        source = mock_of(FunctionSource, firstline=1, assigned_names=frozenset())
        source.lookup.side_effect = known.get
        return BarrierRewriter(source, lambda target: None)


def kernel_source():
    return mock_of(FunctionSource, firstline=1, name="kernel", py_func=len)


class TestLoopRewriter(RewriterContract):
    realization = LoopRewriter
    rewritten = """
    def kernel(a, x):
        while a[0]: pass
    """

    def rewriter(self):
        return LoopRewriter(kernel_source())


class TestKeptLoops(RewriterContract):
    realization = KeptLoops
    rewritten = KEPT

    def rewriter(self):
        return KeptLoops(kernel_source())

    def test_a_rewritten_tree_compiles_and_keeps_its_lines(self):
        """It rewrites nothing: every tree is kept."""
        original = tree(TestLoopRewriter.rewritten)
        assert self.rewriter().visit(original) is original


class TestNamespaceRewriter(RewriterContract):
    realization = NamespaceRewriter
    rewritten = """
    def kernel(a, x):
        a[0] = sh
    """

    def rewriter(self):
        return NamespaceRewriter({"sh": "shared"})
