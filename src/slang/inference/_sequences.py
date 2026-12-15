from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from slang.memory import Context
from slang.semantics import SemanticVector, TemporalSequence

from ._patterns import endpoint_strength
from ._result import ElementTrace


@dataclass(frozen=True)
class _SequenceEvidence:
    completions: dict[str, tuple[float, str]] = field(default_factory=dict)
    matches: dict[tuple[int, str], ElementTrace] = field(default_factory=dict)


def _side(
    pattern: TemporalSequence, rows: Sequence[dict[int, float]], hole: int, direction: int,
) -> list[dict[int, float]]:
    """Best product preceding each observed or missing element in this direction."""
    scores = []
    previous: dict[int, float] = {}
    for index, row in enumerate(rows):
        incoming = {}
        for pos in (*row, hole):
            incoming[pos] = max(
                (value for prev, value in previous.items()
                 if pattern.min_distance <= direction * (pos - prev) <= pattern.max_distance),
                default=0.0 if index else 1.0,
            )
        scores.append(incoming)
        previous = {pos: value * incoming[pos] for pos, value in row.items() if incoming[pos]}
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

    def match(self, context: Context, hole: int) -> _SequenceEvidence:
        evidence = _SequenceEvidence()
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
            left = _side(pattern, rows, hole, 1)
            right = _side(pattern, rows[::-1], hole, -1)[::-1]
            for i, element in enumerate(pattern.elements):
                support = pattern.weight * left[i][hole] * right[i][hole]
                if support:
                    for key, fit in self._outputs[pattern.id, i].items():
                        score = support * fit
                        if score > evidence.completions.get(key, (0.0, ""))[0]:
                            evidence.completions[key] = score, pattern.id

                # A complete occurrence can also inform contextual alignment.
                # Attach importance only to senses participating in that match.
                for pos in rows[i]:
                    support = pattern.weight * left[i][pos] * right[i][pos]
                    if not support:
                        continue
                    for sense in context[pos]:
                        key = pos, sense.concept_id
                        fit = self._matches[pattern.id, i].get(sense.concept_id, 0.0)
                        score = support * fit * sense.prior ** element.importance
                        old = evidence.matches.get(key)
                        if score and (old is None or (score, element.importance) > (old.score, old.importance)):
                            evidence.matches[key] = ElementTrace(
                                pos, sense.concept_id, pattern.id, i, score, element.importance,
                            )
        return evidence
