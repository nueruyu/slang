from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.semantic import LocalSemanticSpace, match_rows

from ._alignment import NOISE_COST
from ._pattern import TemporalLink, TemporalSequence

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Transition:
    link: TemporalLink
    before: _FloatArray
    after: _FloatArray
    importance: tuple[float, float]

    def support(self, before: _FloatArray, after: _FloatArray) -> _FloatArray:
        a, b = self.importance
        agreement = (before * a + after * b + 1.0) / (a + b + 1.0)
        return np.where((before > 0) & (after > 0), agreement * self.link.weight, 0.0)


def combine_transitions(
    semantic: _FloatArray,
    paths: Sequence[Transition],
    left: slice | NDArray[np.intp],
    right: slice | NDArray[np.intp],
    distances: _FloatArray,
) -> None:
    """Pool local edge proposals by their support, independent of enumeration order."""
    numerator = semantic**2
    mass = semantic.copy()
    proximity = 1 / (1 + NOISE_COST * np.maximum(0, distances - 1))
    for path in paths:
        before, after = path.before[left], path.after[right]
        if isinstance(left, slice):
            before, after = before[:, None], after[None, :]
        support = path.support(before, after) * proximity
        numerator += support**2
        mass += support
    np.divide(numerator, mass, out=semantic, where=mass > 0)


def transitions(
    pattern: TemporalSequence,
    local: LocalSemanticSpace,
    rows: _FloatArray,
    weights: Mapping[str, float] | None = None,
) -> tuple[Transition, ...]:
    """Fit each element once per option. Pair matrices remain window-local."""
    fits = [
        match_rows(rows, local, element.vector, weights) for element in pattern.elements
    ]
    return tuple(
        Transition(
            link,
            fits[i],
            fits[i + 1],
            (pattern.elements[i].importance, pattern.elements[i + 1].importance),
        )
        for i, link in enumerate(pattern.links)
        if fits[i].any() and fits[i + 1].any()
    )
