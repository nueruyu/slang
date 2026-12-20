from .._affinity import SparseComparison, VectorComparison
from ._comparisons import compare_vectors


class AdaptiveComparison(VectorComparison):
    """Avoid array setup for short vectors. Eight is NumPy's pairwise summation boundary."""

    def affinity(self, left, right, weights):
        if len(left.coordinates.keys() | right.coordinates.keys()) < 8:
            return SparseComparison().affinity(left, right, weights)
        scores, _ = compare_vectors([left], [right], weights)
        return float(scores[0, 0])
