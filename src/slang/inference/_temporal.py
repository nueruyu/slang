from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from slang.semantics import (
    CompositionProjection,
    LocalSemanticSpace,
    symmetric_errors,
)


@dataclass(frozen=True)
class _TemporalSpan:
    start: int
    stop: int
    children: tuple[int, ...] = ()


def build_temporal_hierarchy(
    rows: Sequence[NDArray[np.float64]],
    local: LocalSemanticSpace,
    projection: CompositionProjection,
) -> tuple[_TemporalSpan, ...]:
    """Adjacent agglomeration; node indices are in bottom-up order."""
    spans = [_TemporalSpan(i, i + 1) for i in range(len(rows))]
    summaries = list(rows)
    active = list(range(len(rows)))
    while len(active) > 1:
        pairs = []
        for i, (left, right) in enumerate(zip(active, active[1:])):
            errors = symmetric_errors(summaries[left], summaries[right])
            best = int(np.argmin(errors))
            pairs.append((float(errors.flat[best]), i, best))
        # Greedy nonoverlapping pairs, rather than fixed-position subdivision.
        # A maximal matching guarantees progress even for dissimilar spans.
        matches: dict[int, int] = {}
        used: set[int] = set()
        for _, i, best in sorted(pairs):
            if i not in used and i + 1 not in used:
                matches[i] = best
                used.update((i, i + 1))

        following = []
        i = 0
        while i < len(active):
            left = active[i]
            if i not in matches:
                following.append(left)
                i += 1
                continue
            right = active[i + 1]
            a, b = divmod(matches[i], len(summaries[right]))
            following.append(len(spans))
            spans.append(
                _TemporalSpan(spans[left].start, spans[right].stop, (left, right))
            )
            # Layout heuristic only. Search retains separate hypotheses.
            summaries.append(
                local.compose(
                    summaries[left][a : a + 1],
                    summaries[right][b : b + 1],
                    projection,
                )
            )
            i += 2
        active = following
    return tuple(spans)
