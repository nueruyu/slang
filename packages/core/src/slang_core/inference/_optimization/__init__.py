from slang_core.semantic import Composition

from .._operations import _Compiler

__all__ = ["compile_shared"]


class _SharedCompiler(_Compiler):
    def __init__(self, projections, folded, connection):
        super().__init__(projections, connection, choices={})
        self.folded = folded

    def visit(self, node, *, predicate=False):
        if node in self.terms:
            return {}
        if self.folded and not predicate and node in self.folded:
            previous = self.folded[node]
            assert isinstance(previous.expression, Composition)
            self.terms[node] = previous.expression
            self.comparisons.extend(previous.comparisons)
            self.requirements.extend(previous.requirements)
            return {}
        return super().visit(node, predicate=predicate)


def compile_shared(item, projections, folded, connection):
    if not item.complete:
        raise ValueError("Incomplete formation")
    compiler = _SharedCompiler(projections, folded, connection)
    reading = compiler.compile(item)
    return None if compiler.alternatives else reading
