from slang_core.semantic import Composition

from .._operations import _Compiler

__all__ = ["compile_shared", "cached_comparisons"]


class _SharedCompiler(_Compiler):
    def __init__(self, projections, folded, connection):
        super().__init__(projections, connection)
        self.folded = folded

    def visit(self, node, *, predicate=False):
        if node in self.terms:
            return {}
        if self.folded and not predicate and node in self.folded:
            previous = self.folded[node]
            assert isinstance(previous.expression, Composition)
            self.operands.add(node)
            self.terms[node] = previous.expression
            self.meanings[node] = previous.meaning
            self.comparisons.extend(previous.comparisons)
            return {}
        return super().visit(node, predicate=predicate)


def compile_shared(item, projections, folded, connection):
    if not item.complete:
        raise ValueError("Incomplete formation")
    return _SharedCompiler(projections, folded, connection).compile(item)


def cached_comparisons(projections):
    """Only share scores for equal, already materialized branch descriptions."""
    from functools import cache

    from .._references import bound_comparisons

    @cache
    def compare(reading, bindings):
        return bound_comparisons(projections, reading, dict(bindings))

    return compare
