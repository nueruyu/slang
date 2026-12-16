from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain

from slang.memory import Context
from slang.semantics import SemanticVector, TemporalFit, TemporalSequence

from ._result import ElementTrace, InterpretationTrace


@dataclass(frozen=True)
class _SequenceEvidence:
    completions: dict[str, tuple[float, str]] = field(default_factory=dict)
    matches: dict[tuple[int, str], ElementTrace] = field(default_factory=dict)
    interpretations: list[InterpretationTrace] = field(default_factory=list)


@dataclass(frozen=True)
class _Path:
    support: float = 1.0
    parts: tuple[tuple[TemporalFit, float], ...] = ()
    prior: float = 1.0
    keys: tuple[str, ...] = ()


def _side(
    pattern: TemporalSequence,
    rows: Sequence[dict[int, _Path]],
    hole: int,
    direction: int,
    boundaries: set[int],
) -> list[dict[int, _Path]]:
    """Align all other elements independently of the sense under evaluation."""
    scores = []
    limit = max((max(row, default=0) for row in rows), default=0)
    max_gap = min(pattern.max_distance, max(hole, limit))
    previous: dict[int, _Path] = {}
    for index, row in enumerate(rows):
        incoming = {}
        for pos in chain(row, (hole,)):
            if not index:
                incoming[pos] = _Path()
                continue
            # A gap skips exactly one control if requested, otherwise none.
            crossed = False
            for gap in range(1, max_gap + 1):
                prev = pos - gap * direction
                if (
                    prev in previous
                    and gap >= pattern.min_distance
                    and crossed == pattern.cross_boundary
                ):
                    path = previous[prev]
                    if pos not in incoming or path.support > incoming[pos].support:
                        incoming[pos] = path
                if prev in boundaries:
                    if crossed or not pattern.cross_boundary:
                        break
                    crossed = True
        scores.append(incoming)
        previous = {
            pos: _Path(
                value.support * incoming[pos].support,
                incoming[pos].parts + value.parts,
                value.prior * incoming[pos].prior,
                value.keys + incoming[pos].keys,
            )
            for pos, value in row.items()
            if value.support and pos in incoming
        }
    return scores


class _SequenceIndex:
    """Score a missing element and observed alternatives using the same alignment."""

    def __init__(
        self,
        patterns: Sequence[TemporalSequence],
        projections: Mapping[str, tuple[SemanticVector, ...]],
        ids: Sequence[str],
        minimum_agreement: float,
    ) -> None:
        self._patterns = patterns
        self._minimum_agreement = minimum_agreement
        self._projections = projections
        self._fits: dict[tuple[str, int], dict[str, TemporalFit]] = {}
        self._matches: dict[tuple[str, int], dict[str, float]] = {}
        self._outputs: dict[tuple[str, int], dict[str, float]] = {}
        eligible = set(ids)
        for pattern in patterns:
            for i, element in enumerate(pattern.elements):
                self._fits[pattern.id, i] = {
                    key: fit
                    for key, levels in projections.items()
                    if (
                        fit := TemporalFit.compare(
                            levels[pattern.depth], element.vector
                        )
                    ).coverage
                }
                matches = {
                    key: fit.membership**element.importance
                    for key, fit in self._fits[pattern.id, i].items()
                    if fit.membership > 0
                }
                self._matches[pattern.id, i] = matches
                self._outputs[pattern.id, i] = {
                    key: matches[key] for key in sorted(eligible & matches.keys())
                }

    def match(
        self,
        context: Context,
        hole: int,
        boundaries: tuple[int, ...] = (),
    ) -> _SequenceEvidence:
        evidence = _SequenceEvidence()
        controls = set(boundaries)
        unknown = TemporalFit(None, 0.0)
        for pattern in self._patterns:
            rows = []
            for i, element in enumerate(pattern.elements):
                matches = self._matches[pattern.id, i]
                fits = self._fits[pattern.id, i]
                row: dict[int, _Path] = {}
                for pos, choices in enumerate(context):
                    if pos == hole:
                        continue
                    for sense in choices:
                        key = sense.concept_id
                        fit = fits.get(key, unknown)
                        if not fit.coverage:
                            continue
                        prior = sense.prior**element.importance
                        strength = matches.get(key, 0.0) * prior
                        if pos not in row or strength > row[pos].support:
                            row[pos] = _Path(
                                strength, ((fit, element.importance),), prior, (key,)
                            )
                rows.append(row)
            left = _side(pattern, rows, hole, 1, controls)
            right = _side(pattern, rows[::-1], hole, -1, controls)[::-1]
            for i, element in enumerate(pattern.elements):
                for pos in sorted(left[i].keys() & right[i].keys()):
                    prefix, suffix = left[i][pos], right[i][pos]
                    support = pattern.weight * prefix.support * suffix.support
                    if pos == hole:
                        observed = TemporalFit.combine((*prefix.parts, *suffix.parts))
                        if observed.membership < self._minimum_agreement:
                            continue
                        for key, fit in self._outputs[pattern.id, i].items():
                            score = (
                                support
                                * fit
                                * self._shared(
                                    pattern, (*prefix.keys, key, *suffix.keys)
                                )
                            )
                            if score > evidence.completions.get(key, (0.0, ""))[0]:
                                evidence.completions[key] = score, pattern.id
                        continue
                    for sense in context[pos]:
                        key = pos, sense.concept_id
                        shared = self._shared(
                            pattern, (*prefix.keys, sense.concept_id, *suffix.keys)
                        )
                        actual_fit = self._fits[pattern.id, i].get(
                            sense.concept_id, unknown
                        )
                        whole = TemporalFit.combine(
                            (
                                *prefix.parts,
                                (actual_fit, element.importance),
                                *suffix.parts,
                            )
                        )
                        evidence.interpretations.append(
                            InterpretationTrace(
                                pos,
                                sense.concept_id,
                                pattern.id,
                                i,
                                actual_fit,
                                pattern.depth,
                                whole,
                                support * shared,
                                tuple(element.vector.coordinates),
                            )
                        )
                        if actual_fit.score <= 0 or whole.score <= 0:
                            continue
                        prior = (
                            prefix.prior
                            * suffix.prior
                            * sense.prior**element.importance
                        )
                        score = pattern.weight * prior * whole.score * shared
                        old = evidence.matches.get(key)
                        if score and (
                            old is None
                            or (score, element.importance) > (old.score, old.importance)
                        ):
                            evidence.matches[key] = ElementTrace(
                                pos,
                                sense.concept_id,
                                pattern.id,
                                i,
                                score,
                                element.importance,
                            )
        return evidence

    def _shared(self, pattern: TemporalSequence, keys: tuple[str, ...]) -> float:
        """A shared topic requires presence, regardless of coordinate magnitude."""
        if not pattern.shared_axes:
            return 1.0
        return float(
            any(
                all(
                    self._projections[k][pattern.depth].coordinates.get(axis, 0) > 0
                    for k in keys
                )
                for axis in pattern.shared_axes
            )
        )
