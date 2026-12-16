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
    support: float = 0.0
    parts: tuple[tuple[TemporalFit, float], ...] = ()
    prior_mass: float = 0.0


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
    previous: dict[int, _Path] = {}
    for index, row in enumerate(rows):
        incoming = {}
        for pos in chain(row, (hole,)):
            if not index:
                incoming[pos] = _Path()
                continue
            link = pattern.links[index - 1 if direction == 1 else -index]
            for gap in range(1, min(link.max_distance, max(hole, limit)) + 1):
                prev = pos - gap * direction
                if prev in previous and gap >= link.min_distance:
                    path = previous[prev]
                    if pos not in incoming or path.support > incoming[pos].support:
                        incoming[pos] = path
                if prev in boundaries:
                    break
        scores.append(incoming)
        previous = {
            pos: _Path(
                value.support + incoming[pos].support,
                incoming[pos].parts + value.parts,
                incoming[pos].prior_mass + value.prior_mass,
            )
            for pos, value in row.items()
            if pos in incoming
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
        specificity: Mapping[str, float],
    ) -> None:
        self._patterns = patterns
        self._minimum_agreement = minimum_agreement
        self._fits: dict[tuple[str, int], dict[str, TemporalFit]] = {}
        self._outputs: dict[tuple[str, int], dict[str, TemporalFit]] = {}
        eligible = set(ids)
        for pattern in patterns:
            for i, element in enumerate(pattern.elements):
                self._fits[pattern.id, i] = {
                    key: fit
                    for key, levels in projections.items()
                    if (
                        fit := TemporalFit.compare(
                            levels[pattern.depth], element.vector, specificity
                        )
                    ).coverage
                }
                self._outputs[pattern.id, i] = {
                    key: fit for key, fit in self._fits[pattern.id, i].items()
                    if key in eligible and fit.score > 0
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
            # Link strength is a confidence scale. Ordered, in-range edges
            # contribute unit structural fit at their declared importance.
            mass = sum(link.importance for link in pattern.links)
            strength = sum(link.weight * link.importance for link in pattern.links) / mass
            links = (TemporalFit(1, 1), mass)
            rows = []
            for i, element in enumerate(pattern.elements):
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
                        score = fit.score * sense.prior * element.importance
                        if pos not in row or score > row[pos].support:
                            row[pos] = _Path(
                                score, ((fit, element.importance),), sense.prior * element.importance,
                            )
                rows.append(row)
            left = _side(pattern, rows, hole, 1, controls)
            right = _side(pattern, rows[::-1], hole, -1, controls)[::-1]
            for i, element in enumerate(pattern.elements):
                for pos in sorted(left[i].keys() & right[i].keys()):
                    prefix, suffix = left[i][pos], right[i][pos]
                    others = (*prefix.parts, *suffix.parts)
                    observed = TemporalFit.combine(others)
                    context_fit = TemporalFit.combine((*others, links))
                    other_mass = sum(w for _, w in others)
                    other_priors = prefix.prior_mass + suffix.prior_mass
                    prior = other_priors / other_mass
                    support = strength * context_fit.score * prior
                    if pos == hole:
                        if not observed.score or observed.score < self._minimum_agreement:
                            continue
                        for key, fit in self._outputs[pattern.id, i].items():
                            score = support * fit.score
                            if score > evidence.completions.get(key, (0.0, ""))[0]:
                                evidence.completions[key] = score, pattern.id
                        continue
                    for sense in context[pos]:
                        key = pos, sense.concept_id
                        actual_fit = self._fits[pattern.id, i].get(
                            sense.concept_id, unknown
                        )
                        whole = TemporalFit.combine(
                            (
                                links,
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
                                support,
                                tuple(element.vector.coordinates),
                                observed,
                            )
                        )
                        if actual_fit.score <= 0 or whole.score <= 0:
                            continue
                        whole_prior = (other_priors + sense.prior * element.importance) / (
                            other_mass + element.importance
                        )
                        score = strength * whole.score * whole_prior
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
