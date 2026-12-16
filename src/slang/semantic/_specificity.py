from collections import Counter
from collections.abc import Mapping
from graphlib import TopologicalSorter
from math import log
from types import MappingProxyType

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
        # Count each concept once per property, even along multiple inheritance paths.
        coverage = Counter(
            axis
            for vectors in projections.values()
            for axis in {
                name for vector in vectors[:levels + 1]
                for name, value in vector.coordinates.items() if value > 0
            }
        )
        size = max(2, len(projections))
        self.weights = MappingProxyType({
            name: axis.specificity if axis.specificity is not None
            else 1 - log(max(1, coverage[name])) / log(size)
            for name, axis in space.concepts.items()
        })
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
        self._parents = {
            a: {b for b, w in axis.vector.coordinates.items() if w > 0}
            for a, axis in space.concepts.items()
        }

    def information(self, vector: SemanticVector) -> float:
        return vector_information(vector, self.weights)

    def _peak(self, vector: SemanticVector) -> float:
        return max(
            (self.weights[a] for a, x in vector.coordinates.items() if x > 0),
            default=0.0,
        )

    def direct_weight(self, left: str, right: str) -> float:
        """A direct comparison can only be as specific as its shared evidence."""
        a, b = self._properties[left][0][0], self._properties[right][0][0]
        return max(
            (self.weights[axis] for axis in a.keys() & b.keys() if a[axis] and b[axis]),
            default=0.0,
        )

    def affinity(self, left: str, right: str) -> float:
        """A shared axis contributes at its first comparable resolution only."""
        scores: dict[str, tuple[float, float]] = {}
        first, second = self._profiles[left], self._profiles[right]
        i = j = 0
        while i < len(first) and j < len(second) and not scores:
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
            peak = min(x, y)
            if not peak:
                continue
            for axis in a.keys() & b.keys():
                if axis in scores or not (a[axis] or b[axis]):
                    continue
                specificity = self.weights[axis]
                proximity = min(specificity, peak) / max(specificity, peak)
                weight = min(specificity, peak) * proximity
                fit = min(a[axis], b[axis]) * (1 - (a[axis] - b[axis]) ** 2)
                scores[axis] = weight, fit * weight

        # A shared descendant already accounts for its broader abstractions.
        redundant: set[str] = set()
        pending = list(scores)
        while pending:
            for parent in self._parents[pending.pop()]:
                if parent not in redundant:
                    redundant.add(parent)
                    pending.append(parent)
        total = mass = 0.0
        for axis in sorted(scores.keys() - redundant):
            weight, score = scores[axis]
            total += weight * score
            mass += weight
        return total / mass if mass else 0.0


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
