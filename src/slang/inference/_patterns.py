from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.semantics import (
    LocalSemanticSpace,
    SemanticVector,
    TemporalLink,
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


@dataclass(frozen=True)
class _Transition:
    link: TemporalLink
    before: _FloatArray
    after: _FloatArray
    importance: tuple[float, float]

    def apply(
        self, result: _FloatArray, left: slice, right: slice, distances: _FloatArray,
    ) -> None:
        before = self.before[left]
        if not before.any():
            return
        valid = (distances >= self.link.min_distance) & (distances <= self.link.max_distance)
        if valid.any():
            after = self.after[right][valid]
            a, b = self.importance
            scores = (
                before[:, None] * a + after[None, :] * b + self.link.importance
            ) / (a + b + self.link.importance)
            scores *= self.link.weight
            scores *= np.logical_and.outer(before > 0, after > 0)
            result[:, valid] = np.maximum(result[:, valid], scores)


def transitions(
    pattern: TemporalSequence, local: LocalSemanticSpace, rows: _FloatArray,
) -> tuple[_Transition, ...]:
    """Fit each element once per option. Pair matrices remain window-local."""
    fits = [
        _endpoint_rows(rows, local, element.vector)
        for element in pattern.elements
    ]
    return tuple(
        _Transition(link, fits[i], fits[i + 1],
                    (pattern.elements[i].importance, pattern.elements[i + 1].importance))
        for i, link in enumerate(pattern.links)
        if fits[i].any() and fits[i + 1].any()
    )
