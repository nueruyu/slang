from collections.abc import Mapping

from ._fit import SemanticFit, comparison_specificity
from ._hierarchy import redundant_axes
from ._space import SemanticSpace
from ._vector import SemanticVector


class SpecificityModel:
    """Compare properties near the specificity attainable by both observations."""

    def __init__(
        self,
        space: SemanticSpace,
        projections: Mapping[str, tuple[SemanticVector, ...]],
        levels: int,
    ) -> None:
        self.weights = space.weights
        self.comparison = space.comparison
        self._properties = {
            key: tuple(
                (v.sparse().coordinates, self._peak(v)) for v in vectors[: levels + 1]
            )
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
            comparable = not a.keys().isdisjoint(b)
            if (
                not comparable
                and x > y
                and i + 1 < len(first)
                and abs(first[i + 1][1] - y) < x - y
            ):
                i += 1
                continue
            if (
                not comparable
                and y > x
                and j + 1 < len(second)
                and abs(second[j + 1][1] - x) < y - x
            ):
                j += 1
                continue
            i += 1
            j += 1
            if comparable:
                break
        else:
            return SemanticVector({}), SemanticVector({})
        return SemanticVector(a), SemanticVector(b)

    def compare(self, left: str, right: str) -> SemanticFit:
        a, b = self._overlap(left, right)
        if not a.coordinates or not b.coordinates:
            return SemanticFit(None, 0)
        score = self.comparison.affinity(a, b, self.weights)
        return SemanticFit(score, 1.0, comparison_specificity(a, b, self.weights))

    def affinity(self, left: str, right: str) -> float:
        return self.compare(left, right).score


def vector_information(
    vector: SemanticVector, weights: Mapping[str, float] | None
) -> float:
    """Expected specificity of a positive property, weighted by its activation."""
    if weights is None:
        return 1.0
    axes = vector.coordinates
    retained = sorted(axes.keys() - redundant_axes(axes, axes, weights))
    mass = sum(axes[a] for a in retained)
    return sum(weights[a] * axes[a] for a in retained) / mass if mass else 0.0
