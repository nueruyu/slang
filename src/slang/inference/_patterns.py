import numpy as np
from numpy.typing import NDArray

from slang.semantics import (
    LocalSemanticSpace,
    SemanticVector,
    TemporalSequence,
)

_FloatArray = NDArray[np.float64]


def _endpoint_rows(
    rows: _FloatArray,
    local: LocalSemanticSpace,
    endpoint: SemanticVector,
) -> _FloatArray:
    target = local.encode((endpoint,))[0]
    requested = ~np.isnan(target)
    actual = rows[:, requested]
    errors = np.where(np.isnan(actual), 1.0, np.square(actual - target[requested]))
    return 1.0 - errors.mean(axis=1)


def pattern_affinities(
    pattern: TemporalSequence,
    index: int,
    local: LocalSemanticSpace,
    before: _FloatArray,
    after: _FloatArray,
) -> _FloatArray:
    """A directed association, used identically on either side of a hole."""
    left, right = pattern.elements[index:index + 2]
    return pattern.links[index].weight * np.outer(
        _endpoint_rows(before, local, left.vector) ** left.importance,
        _endpoint_rows(after, local, right.vector) ** right.importance,
    )


def pattern_vectors(pattern: TemporalSequence) -> tuple[SemanticVector, ...]:
    return tuple(e.vector for e in pattern.elements)
