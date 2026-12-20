from collections.abc import Sequence

from .._specificity import SpecificityModel
from .._vector import SemanticVector
from ._comparison_cache import _ComparisonCache
from ._comparisons import _Matrix


class Specificity(SpecificityModel):
    """Batch comparisons with reuse across repeated profiles."""

    def __init__(self, space, projections, levels):
        super().__init__(space, projections, levels)
        # Identity is local to lexical comparisons. Never project it or add a graph edge.
        lexical = {
            key: (SemanticVector({**vectors[0].coordinates, key: 1.0}),)
            if key in self.weights and vectors
            else vectors[:1]
            for key, vectors in projections.items()
        }
        self._lexical = _ComparisonCache(lexical, self.weights)
        self._comparisons = _ComparisonCache(
            {
                key: lexical[key] + vectors[1 : levels + 1]
                for key, vectors in projections.items()
            },
            self.weights,
        )

    def compare_lexical(
        self,
        left: Sequence[str],
        right: Sequence[str],
    ) -> tuple[_Matrix, _Matrix]:
        """Compare unprojected concepts, including implicit identity."""
        return self._lexical.compare(left, right)

    def compare_profiles(
        self,
        left: Sequence[str],
        right: Sequence[str],
    ) -> tuple[_Matrix, _Matrix]:
        """Compare lexical observations across semantic levels before relational grouping."""
        scores, details = self._comparisons.compare(left, right)
        # Exact identity retains the concept's own specificity at lexical resolution.
        for i, key in enumerate(left):
            for j, other in enumerate(right):
                if key == other and key in self.weights:
                    details[i, j] = self.weights[key]
        return scores, details

    def shared_evidence(self, left: str, right: str) -> tuple[float, float]:
        score, detail = self.compare_profiles((left,), (right,))
        return score.item(), detail.item()
