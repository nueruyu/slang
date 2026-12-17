from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.semantic import LocalSemanticSpace, match_rows

from ._pattern import TemporalLink, TemporalSequence

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Transition:
    link: TemporalLink
    before: _FloatArray
    after: _FloatArray
    importance: tuple[float, float]

    def apply(
        self, result: _FloatArray, left: slice, right: slice, distances: _FloatArray,
    ) -> None:
        self._apply(result, self.before[left, None], self.after[None, right], distances)

    def apply_pairs(
        self, result: _FloatArray, left: NDArray[np.intp], right: NDArray[np.intp],
        distances: _FloatArray,
    ) -> None:
        self._apply(result, self.before[left], self.after[right], distances)

    def _apply(
        self, result: _FloatArray, before: _FloatArray, after: _FloatArray, distances: _FloatArray,
    ) -> None:
        valid = (distances >= self.link.min_distance) & (distances <= self.link.max_distance)
        valid = valid & (before > 0) & (after > 0)
        if valid.any():
            a, b = self.importance
            scores = (before * a + after * b + self.link.importance) / (a + b + self.link.importance)
            np.maximum(result, scores * self.link.weight, out=result, where=valid)


def transitions(
    pattern: TemporalSequence, local: LocalSemanticSpace, rows: _FloatArray,
    weights: Mapping[str, float] | None = None,
) -> tuple[Transition, ...]:
    """Fit each element once per option. Pair matrices remain window-local."""
    fits = [
        match_rows(rows, local, element.vector, weights)
        for element in pattern.elements
    ]
    return tuple(
        Transition(link, fits[i], fits[i + 1],
                    (pattern.elements[i].importance, pattern.elements[i + 1].importance))
        for i, link in enumerate(pattern.links)
        if fits[i].any() and fits[i + 1].any()
    )
