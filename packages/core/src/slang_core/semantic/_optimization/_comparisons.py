"""Compare intact semantic profiles independently of temporal composition."""

from collections.abc import Mapping, Sequence
from itertools import zip_longest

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


def compare_profiles(
    left: Sequence[tuple[SemanticVector, ...]],
    right: Sequence[tuple[SemanticVector, ...]],
    weights: Mapping[str, float],
) -> tuple[_Matrix, _Matrix]:
    """Only compare corresponding semantic resolutions available on both sides."""
    missing = SemanticVector({})
    levels = [
        compare_vectors(a, b, weights)
        for a, b in zip(
            zip_longest(*left, fillvalue=missing),
            zip_longest(*right, fillvalue=missing),
        )
    ]
    if not levels:
        shape = (len(left), len(right))
        return np.zeros(shape), np.zeros(shape)
    return _pool_levels(levels)


def _pool_levels(levels: Sequence[tuple[_Matrix, _Matrix]]) -> tuple[_Matrix, _Matrix]:
    """Average agreement by specificity and retain mean specificity for context scoring.

    Multiplying the two gives mean support across measured levels. A measured
    conflict participates with zero agreement. Disjoint levels supply no weight.
    """
    scores, details = (np.stack(values) for values in zip(*levels, strict=True))
    mass = details.sum(axis=0)
    count = np.count_nonzero(details, axis=0)
    return (
        np.divide(
            (scores * details).sum(axis=0),
            mass,
            out=np.zeros_like(mass),
            where=mass > 0,
        ),
        np.divide(mass, count, out=np.zeros_like(mass), where=count > 0),
    )
