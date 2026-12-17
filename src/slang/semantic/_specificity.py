from collections.abc import Mapping, Sequence
from graphlib import TopologicalSorter
from math import log
from types import MappingProxyType

from ._comparison_cache import _ComparisonCache
from ._comparisons import _Matrix
from ._fit import SemanticFit
from ._space import SemanticSpace
from ._vector import SemanticVector


class Specificity:
    """Compare properties near the specificity attainable by both observations."""

    def __init__(
        self,
        space: SemanticSpace,
        projections: Mapping[str, tuple[SemanticVector, ...]],
        levels: int,
    ) -> None:
        self._parents = {
            a: {b for b, w in axis.vector.coordinates.items() if w > 0}
            for a, axis in space.concepts.items()
        }
        automatic = hierarchy_specificity(self._parents)
        self.weights = MappingProxyType({
            name: axis.specificity if axis.specificity is not None else automatic[name]
            for name, axis in space.concepts.items()
        })
        self._comparisons = _ComparisonCache(
            {key: vectors[:levels + 1] for key, vectors in projections.items()}, self.weights,
        )
        self._properties = {
            key: tuple((v.coordinates, self._peak(v)) for v in vectors[:levels + 1])
            for key, vectors in projections.items()
        }
        # Identity participates in comparison without a cycle in the stored graph.
        self._profiles = {}
        for key, profile in self._properties.items():
            if key in self.weights and profile[0][0] != {key: 1}:
                profile = (({key: 1.0}, self.weights[key]), *profile)
            self._profiles[key] = profile

    def information(self, vector: SemanticVector) -> float:
        return vector_information(vector, self.weights)

    def _peak(self, vector: SemanticVector) -> float:
        return max(
            (self.weights[a] for a, x in vector.coordinates.items() if x > 0),
            default=0.0,
        )

    def _overlap(self, left: str, right: str) -> tuple[SemanticVector, SemanticVector]:
        """Compare at the first shared scale, excluding redundant ancestors."""
        first, second = self._profiles[left], self._profiles[right]
        i = j = 0
        while i < len(first) and j < len(second):
            a, x = first[i]
            b, y = second[j]
            comparable = any(a[k] or b[k] for k in a.keys() & b.keys())
            if not comparable and x > y and i + 1 < len(first) and abs(first[i + 1][1] - y) < x - y:
                i += 1
                continue
            if not comparable and y > x and j + 1 < len(second) and abs(second[j + 1][1] - x) < y - x:
                j += 1
                continue
            i += 1
            j += 1
            if comparable:
                break
        else:
            return SemanticVector({}), SemanticVector({})
        axes = {k for k in a.keys() & b.keys() if a[k] or b[k]}

        # A shared descendant already accounts for its broader abstractions.
        redundant: set[str] = set()
        pending = list(axes)
        while pending:
            for parent in self._parents[pending.pop()]:
                if parent not in redundant:
                    redundant.add(parent)
                    pending.append(parent)
        shared = axes - redundant
        return (
            SemanticVector({k: a[k] for k in shared}),
            SemanticVector({k: b[k] for k in shared}),
        )

    def compare(self, left: str, right: str) -> SemanticFit:
        a, b = self._overlap(left, right)
        return SemanticFit.compare(a, b, self.weights)

    def compare_profiles(
        self, left: Sequence[str], right: Sequence[str],
    ) -> tuple[_Matrix, _Matrix]:
        """Compare lexical observations across semantic levels before temporal grouping."""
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

    def affinity(self, left: str, right: str) -> float:
        return self.compare(left, right).score


def hierarchy_specificity(parents: Mapping[str, set[str]]) -> dict[str, float]:
    """Estimate specificity from complete descendant sets, independent of search depth."""
    graph = TopologicalSorter()
    for child, axes in parents.items():
        graph.add(child)
        for axis in axes:
            if axis not in parents:
                raise ValueError(f"Unknown parent {axis} for {child}")
            graph.add(axis, child)

    descendants: dict[str, set[str]] = {}
    weights = {}
    scale = log(max(2, len(parents)))
    for child in graph.static_order():
        covered = descendants.pop(child, set())
        covered.add(child)
        weights[child] = 1 - log(len(covered)) / scale
        for axis in parents[child]:
            descendants.setdefault(axis, set()).update(covered)
    return weights


def vector_information(vector: SemanticVector, weights: Mapping[str, float] | None) -> float:
    """Expected specificity of a positive property, weighted by its activation."""
    if weights is None:
        return 1.0
    mass = sum(vector.coordinates.values())
    return sum(weights[a] * x for a, x in vector.coordinates.items()) / mass if mass else 0.0
