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
    local: LocalSemanticSpace,
    before: _FloatArray,
    after: _FloatArray,
) -> _FloatArray:
    """A directed association, used identically on either side of a hole."""
    scores = np.zeros((len(before), len(after)))
    for left, right in zip(pattern.elements, pattern.elements[1:]):
        transition = np.outer(
            _endpoint_rows(before, local, left.vector) ** left.importance,
            _endpoint_rows(after, local, right.vector) ** right.importance,
        )
        scores = np.maximum(scores, pattern.weight * transition)
    if pattern.shared_axes:
        columns = local.columns(pattern.shared_axes)
        left = np.nan_to_num(before[:, columns], nan=0.0)
        right = np.nan_to_num(after[:, columns], nan=0.0)
        a, b = left[:, None, :], right[None, :, :]
        shared = ((a > 0) & (b > 0)).any(axis=2)
        scores *= shared
    return scores


def pattern_vectors(pattern: TemporalSequence) -> tuple[SemanticVector, ...]:
    return (
        *(e.vector for e in pattern.elements),
        SemanticVector(dict.fromkeys(pattern.shared_axes, 1.0)),
    )
