from slang_core.semantic import Composition

from .._operations import _Compiler

__all__ = ["compile_shared"]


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
            self.terms[node] = previous.expression
            self.meanings[node] = previous.meaning
            self.comparisons.extend(previous.comparisons)
            return {}
        return super().visit(node, predicate=predicate)


def compile_shared(item, projections, folded, connection):
    if not item.complete:
        raise ValueError("Incomplete formation")
    return _SharedCompiler(projections, folded, connection).compile(item)
