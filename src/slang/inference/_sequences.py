from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from slang.memory import Context
from slang.scoring import PatternEvidence, sequence_support
from slang.semantic import SemanticFit, SemanticVector
from slang.temporal import AlignmentPath, TemporalSequence, align_side

from ._result import ElementTrace, InterpretationTrace


@dataclass(frozen=True)
class _SequenceEvidence:
    completions: dict[str, PatternEvidence] = field(default_factory=dict)
    matches: dict[tuple[int, str], ElementTrace] = field(default_factory=dict)
    interpretations: list[InterpretationTrace] = field(default_factory=list)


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
        self._fits: dict[tuple[str, int], dict[str, SemanticFit]] = {}
        self._outputs: dict[tuple[str, int], dict[str, SemanticFit]] = {}
        eligible = set(ids)
        for pattern in patterns:
            for i, element in enumerate(pattern.elements):
                self._fits[pattern.id, i] = {
                    key: fit
                    for key, levels in projections.items()
                    if (
                        fit := SemanticFit.compare(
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
        alternatives: Context = (),
    ) -> _SequenceEvidence:
        evidence = _SequenceEvidence()
        controls = set(boundaries)
        unknown = SemanticFit(None, 0.0)
        for pattern in self._patterns:
            # Link strength is a confidence scale. Ordered, in-range edges
            # contribute unit structural fit at their declared importance.
            mass = sum(link.importance for link in pattern.links)
            strength = sum(link.weight * link.importance for link in pattern.links) / mass
            links = (SemanticFit(1, 1), mass)
            rows = []
            focal_positions = []
            for i, element in enumerate(pattern.elements):
                fits = self._fits[pattern.id, i]
                row: dict[int, AlignmentPath] = {}
                for pos, choices in enumerate(context):
                    if pos == hole:
                        continue
                    for sense in choices:
                        key = sense.concept_id
                        fit = fits.get(key, unknown)
                        if not fit.coverage:
                            continue
                        score = fit.support * sense.prior * element.importance
                        if pos not in row or score > row[pos].support:
                            row[pos] = AlignmentPath(
                                score, ((fit, element.importance),), sense.prior * element.importance,
                            )
                rows.append(row)
                focal_positions.append([
                    pos for pos, senses in enumerate(alternatives)
                    if len(senses) > 1 and pos not in row and any(s.concept_id in fits for s in senses)
                ])
            left = align_side(pattern, rows, hole, 1, controls, focal_positions)
            right = align_side(pattern, rows[::-1], hole, -1, controls, focal_positions[::-1])[::-1]
            for i, element in enumerate(pattern.elements):
                for pos in sorted(left[i].keys() & right[i].keys()):
                    prefix, suffix = left[i][pos], right[i][pos]
                    others = (*prefix.parts, *suffix.parts)
                    observed = SemanticFit.combine(others)
                    context_fit = SemanticFit.combine((*others, links))
                    other_mass = sum(w for _, w in others)
                    other_priors = prefix.prior_mass + suffix.prior_mass
                    prior = other_priors / other_mass
                    support = sequence_support(strength, context_fit, prior)
                    if pos == hole:
                        if not observed.score or observed.score < self._minimum_agreement:
                            continue
                        for key, fit in self._outputs[pattern.id, i].items():
                            candidate = PatternEvidence(
                                pattern.id, observed, fit, context_fit, strength, prior,
                            )
                            previous = evidence.completions.get(key)
                            if candidate.score > (previous.score if previous else 0):
                                evidence.completions[key] = candidate
                        continue
                    for sense in context[pos]:
                        key = pos, sense.concept_id
                        actual_fit = self._fits[pattern.id, i].get(
                            sense.concept_id, unknown
                        )
                        whole = SemanticFit.combine(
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
                                element.importance,
                            )
                        )
                        if actual_fit.score <= 0 or whole.score <= 0:
                            continue
                        whole_prior = (other_priors + sense.prior * element.importance) / (
                            other_mass + element.importance
                        )
                        score = sequence_support(strength, whole, whole_prior)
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
