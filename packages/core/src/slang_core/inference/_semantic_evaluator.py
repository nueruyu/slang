"""Semantic evaluation keyed by the selected formation and its operands."""

from collections.abc import Iterator

from slang_core.inference._semantic_compiler import iter_interpretations
from slang_core.models.possibility import Alternatives
from slang_core.models.possibility._interpretation import Interpretation
from slang_core.models.relational._formation import Formation
from slang_core.models.semantic import TurnProjections


class SemanticEvaluator:
    def __init__(self, space):
        self._projections = TurnProjections(space)
        self._results = {}

    def update_space(self, space):
        """Use current definitions for new operations without restarting retained work."""
        if space is not self._projections.space:
            self._projections = TurnProjections(space)

    def evaluate(self, operation: Formation) -> Iterator[Interpretation]:
        if operation not in self._results:
            self._results[operation] = Alternatives(
                iter_interpretations((operation,), self._projections)
            )
        return iter(self._results[operation])

    @property
    def results(self):
        return {operation: rows.evaluated for operation, rows in self._results.items()}
