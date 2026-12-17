from collections.abc import Mapping, Sequence
from graphlib import TopologicalSorter
from math import sqrt

from ._comparison_cache import _ComparisonCache
from ._comparisons import _Matrix
from ._fit import SemanticFit
from ._hierarchy import _HierarchyWeights, redundant_axes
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
        parents = {
            a: {b for b, w in axis.vector.coordinates.items() if w > 0}
            for a, axis in space.concepts.items()
        }
        automatic = hierarchy_specificity(parents)
        self.weights = _HierarchyWeights({
            name: axis.specificity if axis.specificity is not None else automatic[name]
            for name, axis in space.concepts.items()
        }, parents)
        # Identity is local to lexical comparisons. Never project it or add a graph edge.
        lexical = {
            key: (SemanticVector({**vectors[0].coordinates, key: 1.0}),)
            if key in self.weights and vectors else vectors[:1]
            for key, vectors in projections.items()
        }
        self._lexical = _ComparisonCache(lexical, self.weights)
        self._comparisons = _ComparisonCache({
            key: lexical[key] + vectors[1:levels + 1] for key, vectors in projections.items()
        }, self.weights)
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

        shared = axes - redundant_axes(a, b, self.weights)
        return (
            SemanticVector({k: a[k] for k in shared}),
            SemanticVector({k: b[k] for k in shared}),
        )

    def compare(self, left: str, right: str) -> SemanticFit:
        a, b = self._overlap(left, right)
        return SemanticFit.compare(a, b, self.weights)

    def compare_lexical(
        self, left: Sequence[str], right: Sequence[str],
    ) -> tuple[_Matrix, _Matrix]:
        """Compare unprojected concepts, including implicit identity."""
        return self._lexical.compare(left, right)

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
    """Blend hierarchy depth with specificity based on inclusive subtree size."""
    for child, axes in parents.items():
        for axis in axes:
            if axis not in parents:
                raise ValueError(f"Unknown parent {axis} for {child}")

    # The virtual root has depth zero and is absent from the concept count.
    order = tuple(TopologicalSorter(parents).static_order())
    depth: dict[str, int] = {}
    for child in order:
        depth[child] = 1 + max((depth[p] for p in parents[child]), default=0)

    descendants: dict[str, set[str]] = {}
    weights = {}
    for child in reversed(order):
        covered = descendants.pop(child, set())
        covered.add(child)
        by_depth = 1 - 0.8 ** depth[child]
        by_share = 1 - sqrt(len(covered) / len(parents))
        weights[child] = (by_depth + by_share) / 2
        for axis in parents[child]:
            descendants.setdefault(axis, set()).update(covered)
    return weights


def vector_information(vector: SemanticVector, weights: Mapping[str, float] | None) -> float:
    """Expected specificity of a positive property, weighted by its activation."""
    if weights is None:
        return 1.0
    axes = vector.coordinates
    retained = sorted(axes.keys() - redundant_axes(axes, axes, weights))
    mass = sum(axes[a] for a in retained)
    return sum(weights[a] * axes[a] for a in retained) / mass if mass else 0.0
