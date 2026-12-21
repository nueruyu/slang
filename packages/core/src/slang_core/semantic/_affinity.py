"""Comparison rules for a pair of semantic projections."""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from ._hierarchy import redundant_axes
from ._vector import SemanticVector


class VectorComparison(ABC):
    @abstractmethod
    def affinity(
        self, left: SemanticVector, right: SemanticVector, weights: Mapping[str, float]
    ) -> float:
        """Specificity-weighted overlap, counting each shared ancestor once."""


class SparseComparison(VectorComparison):
    def affinity(self, left, right, weights):
        x, y = left.coordinates, right.coordinates
        shared = mass = 0.0
        for axis in sorted((x.keys() | y.keys()) - redundant_axes(x, y, weights)):
            u, v = x.get(axis, 0.0), y.get(axis, 0.0)
            shared += min(abs(u), abs(v)) * (1 if u * v > 0 else -1) * weights[axis]
            mass += (abs(u) + abs(v)) * weights[axis]
        return 2 * shared / mass if mass else 0.0
