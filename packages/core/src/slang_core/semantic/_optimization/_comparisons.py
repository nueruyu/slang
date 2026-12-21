"""Numerical comparison of sparse vector batches."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .._fit import comparison_specificity
from .._vector import SemanticVector
from ._matrix import LocalSemanticSpace, semantic_affinities

_Matrix = NDArray[np.float64]


def compare_vectors(
    left: Sequence[SemanticVector],
    right: Sequence[SemanticVector],
    weights: Mapping[str, float] | None,
) -> tuple[_Matrix, _Matrix]:
    """Return union affinity and the specificity of shared active axes."""
    left = tuple(v.sparse() for v in left)
    right = tuple(v.sparse() for v in right)
    space = LocalSemanticSpace.from_vectors((*left, *right))
    scores = semantic_affinities(
        space.encode(left),
        space.encode(right),
        space.relevance(weights),
        space.ancestor_pairs(weights),
    )
    if weights is None:
        return scores, np.ones_like(scores)
    details = np.array(
        [[comparison_specificity(a, b, weights) for b in right] for a in left]
    )
    return scores, details
