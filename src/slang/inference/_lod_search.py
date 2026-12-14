from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from heapq import nlargest
from itertools import product
from math import prod

from slang.language import LexicalSense
from slang.semantics import Concept, SemanticSpace, SemanticVector

from ._composition_rule import CompositionRule
from ._grouping import _ConceptGroup, group_senses
from ._lod_policy import LodSearchPolicy
from ._result import LodLevelTrace, LodSelection
from ._scoring import (
    Score,
    ScoringPolicy,
    SlotScore,
    project_relations,
    score_candidate,
    score_relations,
)


@dataclass(frozen=True)
class _SearchRegion:
    rule: CompositionRule
    choices: tuple[tuple[LexicalSense, ...], ...]


@dataclass(frozen=True)
class _GroupCombination:
    rule: CompositionRule
    groups: tuple[_ConceptGroup, ...]
    score: Score

    def region(self) -> _SearchRegion:
        return _SearchRegion(self.rule, tuple(group.members for group in self.groups))

    def trace(self) -> LodSelection:
        return LodSelection(
            self.rule.id,
            tuple(
                tuple(sense.concept_id for sense in group.members)
                for group in self.groups
            ),
            tuple(group.vector for group in self.groups),
            self.score,
        )


def _evaluate_groups(
    rule: CompositionRule,
    groups: tuple[tuple[_ConceptGroup, ...], ...],
    space: SemanticSpace,
    policy: ScoringPolicy,
    depth: int,
) -> Iterator[_GroupCombination]:
    targets = tuple(space.project(slot.target, depth) for slot in rule.slots)
    slot_scores = tuple(
        tuple(SlotScore(group.vector.squared_errors(target), ()) for group in choices)
        for choices, target in zip(groups, targets, strict=True)
    )
    relations = project_relations(space, rule, depth)

    for indices in product(*(range(len(choices)) for choices in groups)):
        selected = tuple(
            choices[index] for choices, index in zip(groups, indices, strict=True)
        )
        slots = tuple(
            scores[index] for scores, index in zip(slot_scores, indices, strict=True)
        )
        vectors = tuple(group.vector for group in selected)
        score = score_candidate(
            tuple(group.prior for group in selected),
            slots,
            policy,
            score_relations(rule, vectors, relations),
        )
        # Coarse compatibility is not a hard constraint.
        yield _GroupCombination(rule, selected, score)


def refine_regions(
    regions: Sequence[_SearchRegion],
    concepts: Mapping[str, Concept],
    space: SemanticSpace,
    policy: ScoringPolicy,
    lod: LodSearchPolicy,
) -> tuple[tuple[_SearchRegion, ...], tuple[LodLevelTrace, ...]]:
    frontier = tuple(regions)
    traces: list[LodLevelTrace] = []

    for depth in range(lod.levels, 0, -1):
        if not frontier:
            break
        concept_ids = {
            sense.concept_id
            for region in frontier
            for choices in region.choices
            for sense in choices
        }
        projections = {
            concept_id: space.project(concepts[concept_id].vector, depth)
            for concept_id in concept_ids
        }
        grouped = tuple(
            (
                region.rule,
                tuple(
                    group_senses(choices, projections, lod.bins)
                    for choices in region.choices
                ),
            )
            for region in frontier
        )
        evaluated = sum(
            prod(len(choices) for choices in groups) for _, groups in grouped
        )
        retained = nlargest(
            lod.beam_width,
            (
                combination
                for rule, groups in grouped
                for combination in _evaluate_groups(rule, groups, space, policy, depth)
            ),
            key=lambda combination: combination.score.total,
        )
        traces.append(
            LodLevelTrace(depth, evaluated, tuple(item.trace() for item in retained))
        )
        # Each child stays within its selected parent region.
        frontier = tuple(item.region() for item in retained)

    return frontier, tuple(traces)
