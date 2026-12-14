from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log

import numpy as np
from numpy.typing import NDArray

from slang.language import LexicalSense
from slang.semantics import (
    BackgroundEntry,
    CompositionProjection,
    LocalSemanticSpace,
    SemanticSpace,
    SemanticVector,
    fixed_axis_errors,
    matching_errors,
)

from ._composition_rule import CompositionRelation, CompositionRule
from ._multiscale_policy import MultiscaleSearchPolicy
from ._scoring import ScoringPolicy, score_candidate, score_slot
from ._temporal import _TemporalSpan

_FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class _Hypothesis:
    vector: _FloatArray
    senses: tuple[LexicalSense, ...]
    inside: float
    local_score: float
    background_bonus: float
    background_id: str | None
    children: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class _PossibilityGroup:
    members: tuple[_Hypothesis, ...]

    @property
    def best(self) -> _Hypothesis:
        return self.members[0]


@dataclass(frozen=True)
class _SpanResult:
    groups: tuple[_PossibilityGroup, ...]
    evaluated: int
    discarded_groups: int


def retain_groups(
    hypotheses: Sequence[_Hypothesis],
    local: LocalSemanticSpace,
    depth: int,
    policy: MultiscaleSearchPolicy,
    *,
    preserve_leaves: bool = False,
) -> _SpanResult:
    ordered = sorted(hypotheses, key=lambda item: -item.inside)
    if depth:
        cells: dict[tuple[int, ...], list[_Hypothesis]] = {}
        for item in ordered:
            key = local.quantized_key(item.vector, policy.lod.bins)
            cells.setdefault(key, []).append(item)
        groups = tuple(_PossibilityGroup(tuple(items)) for items in cells.values())
    else:
        groups = tuple(_PossibilityGroup((item,)) for item in ordered)
    # Keep all lexical groups until their parent can consider context.
    # Internal spans, not individual words, are bounded by the beam.
    limit = len(groups) if preserve_leaves else policy.lod.beam_width
    return _SpanResult(groups[:limit], len(hypotheses), max(0, len(groups) - limit))


def _crossing_relations(
    spans: Sequence[_TemporalSpan],
    rule: CompositionRule,
    relations: Sequence[CompositionRelation],
) -> dict[int, list[tuple[int, int, CompositionRelation]]]:
    by_role = {slot.role: i for i, slot in enumerate(rule.slots)}
    parents = {
        child: i for i, span in enumerate(spans) for child in span.children
    }
    crossing: dict[int, list[tuple[int, int, CompositionRelation]]] = {}
    for relation in relations:
        left, right = sorted((by_role[relation.left_role], by_role[relation.right_role]))
        owner = left
        while spans[owner].stop <= right:
            owner = parents[owner]
        crossing.setdefault(owner, []).append((left, right, relation))
    return crossing


class _SpanSearch:
    """Evaluate local compositions and score each relation once at its LCA."""

    def __init__(
        self,
        space: SemanticSpace,
        local: LocalSemanticSpace,
        projection: CompositionProjection,
        vectors: Mapping[str, SemanticVector],
        targets: Sequence[SemanticVector],
        background: Sequence[BackgroundEntry],
        spans: Sequence[_TemporalSpan],
        rule: CompositionRule,
        relations: Sequence[CompositionRelation],
        scoring: ScoringPolicy,
        policy: MultiscaleSearchPolicy,
        depth: int,
    ) -> None:
        self.space = space
        self.local = local
        self.projection = projection
        self.vectors = vectors
        self.rows = dict(zip(vectors, local.encode(tuple(vectors.values())), strict=True))
        self.targets = local.encode(targets)
        self.background = tuple(background)
        self.spans = spans
        self.rule = rule
        self.crossing = _crossing_relations(spans, rule, relations)
        self.scoring = scoring
        self.policy = policy
        self.depth = depth
        self._background_rows: dict[int, tuple[_FloatArray, tuple[str, ...]]] = {}

    def _background_scores(
        self, rows: _FloatArray, length: int
    ) -> tuple[_FloatArray, tuple[str | None, ...]]:
        if not self.policy.background_weight:
            return np.zeros(len(rows)), (None,) * len(rows)
        if length not in self._background_rows:
            entries = tuple(
                entry for entry in self.background
                if entry.span_length is None or entry.span_length == length
            )
            self._background_rows[length] = (
                self.local.encode(tuple(entry.vector for entry in entries)),
                tuple(entry.id for entry in entries),
            )
        references, ids = self._background_rows[length]
        if not ids:
            return np.zeros(len(rows)), (None,) * len(rows)
        similarities = 1.0 - matching_errors(rows, references)
        best = similarities.argmax(axis=1)
        values = similarities[np.arange(len(rows)), best]
        # Bound the total bonus over the temporal hierarchy.
        bonuses = values * (self.policy.background_weight / len(self.spans))
        return bonuses, tuple(ids[i] if values[j] > 0.0 else None for j, i in enumerate(best))

    def _leaf(self, index: int, senses: Sequence[LexicalSense]) -> _SpanResult:
        rows = np.stack([self.rows[sense.concept_id] for sense in senses])
        bonuses, evidence = self._background_scores(rows, 1)
        if self.depth:
            errors = matching_errors(rows, self.targets[index : index + 1])[:, 0]
            scores = [
                log(sense.prior) - self.scoring.semantic_weight * error
                for sense, error in zip(senses, errors, strict=True)
            ]
            valid = [True] * len(senses)
        else:
            slot_scores = [
                score_candidate(
                    (sense.prior,),
                    (
                        score_slot(
                            self.space,
                            self.vectors[sense.concept_id],
                            self.rule.slots[index].target,
                        ),
                    ),
                    self.scoring,
                )
                for sense in senses
            ]
            scores = [score.total for score in slot_scores]
            valid = [score.compatible for score in slot_scores]
        hypotheses = [
            _Hypothesis(
                row, (sense,), float(score + bonus), float(score + bonus),
                float(bonus), entry,
            )
            for sense, row, score, bonus, entry, eligible in zip(
                senses, rows, scores, bonuses, evidence, valid, strict=True
            )
            if eligible
        ]
        result = retain_groups(
            hypotheses, self.local, self.depth, self.policy, preserve_leaves=True
        )
        return _SpanResult(result.groups, len(senses), result.discarded_groups)

    def _merge(
        self, index: int, left: _SpanResult, right: _SpanResult
    ) -> _SpanResult:
        if not left.groups or not right.groups:
            return _SpanResult((), 0, 0)
        span = self.spans[index]
        left_span, right_span = (self.spans[i] for i in span.children)
        left_best = tuple(group.best for group in left.groups)
        right_best = tuple(group.best for group in right.groups)
        rows = self.local.compose(
            np.stack([item.vector for item in left_best]),
            np.stack([item.vector for item in right_best]),
            self.projection,
        )
        shape = (len(left_best), len(right_best))
        penalties = np.zeros(shape)
        for a, b, relation in self.crossing.get(index, ()):
            columns = self.local.columns(relation.axes)
            lhs = np.stack([
                self.rows[item.senses[a - left_span.start].concept_id]
                for item in left_best
            ])[:, columns]
            rhs = np.stack([
                self.rows[item.senses[b - right_span.start].concept_id]
                for item in right_best
            ])[:, columns]
            penalties += (
                self.scoring.semantic_weight * relation.weight
                * fixed_axis_errors(lhs, rhs)
            )
        bonuses, evidence = self._background_scores(rows, span.stop - span.start)
        local_scores = bonuses - penalties.ravel()
        hypotheses = []
        for i, lhs in enumerate(left_best):
            for j, rhs in enumerate(right_best):
                k = i * shape[1] + j
                local_score = float(local_scores[k])
                hypotheses.append(
                    _Hypothesis(
                        rows[k],
                        lhs.senses + rhs.senses,
                        lhs.inside + rhs.inside + local_score,
                        local_score,
                        lhs.background_bonus + rhs.background_bonus + float(bonuses[k]),
                        evidence[k],
                        (i, j),
                    )
                )
        return retain_groups(hypotheses, self.local, self.depth, self.policy)

    def evaluate(
        self, choices: Sequence[Sequence[LexicalSense]]
    ) -> tuple[_SpanResult, ...]:
        results: list[_SpanResult] = []
        for i, span in enumerate(self.spans):
            if not span.children:
                results.append(self._leaf(i, choices[i]))
            else:
                left, right = span.children
                results.append(self._merge(i, results[left], results[right]))
        return tuple(results)
