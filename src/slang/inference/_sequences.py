from collections.abc import Mapping, Sequence

from slang.memory import Context
from slang.semantics import SemanticVector, TemporalSequence

from ._patterns import endpoint_strength


def _side(
    pattern: TemporalSequence, rows: Sequence[dict[int, float]], hole: int, direction: int,
) -> list[float]:
    """Best product for each prefix ending within one legal gap of the hole."""
    scores = [1.0]
    previous: dict[int, float] = {}

    def adjacent(position: int) -> float:
        return max(
            (value for pos, value in previous.items()
             if pattern.min_distance <= direction * (position - pos) <= pattern.max_distance),
            default=0.0,
        )

    for index, row in enumerate(rows):
        previous = {
            pos: value * (adjacent(pos) if index else 1.0)
            for pos, value in row.items() if direction * (hole - pos) > 0
        }
        scores.append(adjacent(hole))
    return scores


class _SequenceIndex:
    """Match observations at the authored resolution before candidate pruning."""

    def __init__(
        self, patterns: Sequence[TemporalSequence],
        projections: Mapping[str, tuple[SemanticVector, ...]], ids: Sequence[str],
    ) -> None:
        self._patterns = patterns
        self._matches: dict[tuple[str, int], dict[str, float]] = {}
        self._outputs: dict[tuple[str, int], dict[str, float]] = {}
        eligible = set(ids)
        for pattern in patterns:
            for i, element in enumerate(pattern.elements):
                matches = {
                    key: score ** element.importance
                    for key, levels in projections.items()
                    if (score := endpoint_strength(levels[pattern.depth], element.vector)) > 0
                }
                self._matches[pattern.id, i] = matches
                self._outputs[pattern.id, i] = {
                    key: matches[key] for key in sorted(eligible & matches.keys())
                }

    def completions(
        self, context: Context, hole: int,
    ) -> dict[str, tuple[float, str]]:
        best: dict[str, tuple[float, str]] = {}
        for pattern in self._patterns:
            rows = []
            for i, element in enumerate(pattern.elements):
                matches = self._matches[pattern.id, i]
                row = {}
                for pos, choices in enumerate(context):
                    if pos == hole:
                        continue
                    for sense in choices:
                        match = matches.get(sense.concept_id, 0.0)
                        if match:
                            score = match * sense.prior ** element.importance
                            row[pos] = max(row.get(pos, 0.0), score)
                rows.append(row)
            left = _side(pattern, rows[:-1], hole, 1)
            right = _side(pattern, rows[:0:-1], hole, -1)
            for i, (prefix, suffix) in enumerate(zip(left, reversed(right), strict=True)):
                support = pattern.weight * prefix * suffix
                if not support:
                    continue
                for key, fit in self._outputs[pattern.id, i].items():
                    score = support * fit
                    if score > best.get(key, (0.0, ""))[0]:
                        best[key] = score, pattern.id
        return best
