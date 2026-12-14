from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, log
from statistics import fmean
from types import MappingProxyType

from slang.semantics import SemanticSpace, SemanticVector

from ._composition_rule import CompositionRelation, CompositionRule


@dataclass(frozen=True)
class ScoringPolicy:
    semantic_weight: float = 4.0
    coarse_weight: float = 0.25
    max_slot_error: float = 0.5
    ambiguity_margin: float = 1e-9

    def __post_init__(self) -> None:
        if not isfinite(self.semantic_weight) or self.semantic_weight <= 0.0:
            raise ValueError("semantic_weight must be finite and positive")
        if not 0.0 <= self.coarse_weight <= 1.0:
            raise ValueError("coarse_weight must be in [0, 1]")
        if not 0.0 <= self.max_slot_error < 1.0:
            raise ValueError("max_slot_error must be in [0, 1)")
        if not isfinite(self.ambiguity_margin) or self.ambiguity_margin < 0.0:
            raise ValueError("ambiguity_margin must be finite and nonnegative")


@dataclass(frozen=True)
class SlotScore:
    errors: Mapping[str, float]
    abstraction_errors: tuple[Mapping[str, float], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "errors", MappingProxyType(dict(self.errors)))
        object.__setattr__(
            self,
            "abstraction_errors",
            tuple(MappingProxyType(dict(errors)) for errors in self.abstraction_errors),
        )

    @property
    def fine_error(self) -> float:
        return fmean(self.errors.values())

    @property
    def coarse_error(self) -> float:
        if not self.abstraction_errors:
            return self.fine_error
        return fmean(fmean(errors.values()) for errors in self.abstraction_errors)


@dataclass(frozen=True)
class RelationScore:
    relation: CompositionRelation
    errors: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "errors", MappingProxyType(dict(self.errors)))

    @property
    def penalty(self) -> float:
        return self.relation.weight * fmean(self.errors.values())


@dataclass(frozen=True)
class Score:
    lexical_log_prior: float
    semantic_penalty: float
    compatible: bool
    slots: tuple[SlotScore, ...]
    relations: tuple[RelationScore, ...] = ()
    background_bonus: float = 0.0

    @property
    def total(self) -> float:
        return self.lexical_log_prior - self.semantic_penalty + self.background_bonus


def score_slot(
    space: SemanticSpace, actual: SemanticVector, target: SemanticVector
) -> SlotScore:
    target_levels = space.abstraction_levels(target)
    actual_levels = space.abstraction_levels(actual)
    empty = SemanticVector({})
    return SlotScore(
        actual.squared_errors(target),
        tuple(
            (actual_levels[index] if index < len(actual_levels) else empty)
            .squared_errors(level)
            for index, level in enumerate(target_levels[1:], start=1)
        ),
    )


def score_candidate(
    priors: Sequence[float],
    slots: tuple[SlotScore, ...],
    policy: ScoringPolicy,
    relations: tuple[RelationScore, ...] = (),
) -> Score:
    # Coarse and fine errors are correlated features, not independent likelihoods.
    error = sum(
        (1.0 - policy.coarse_weight) * slot.fine_error
        + policy.coarse_weight * slot.coarse_error
        for slot in slots
    )
    return Score(
        lexical_log_prior=sum(log(prior) for prior in priors),
        semantic_penalty=policy.semantic_weight * (
            error + sum(relation.penalty for relation in relations)
        ),
        compatible=all(slot.fine_error <= policy.max_slot_error for slot in slots),
        slots=slots,
        relations=relations,
    )


def project_relations(
    space: SemanticSpace, rule: CompositionRule, depth: int
) -> tuple[CompositionRelation, ...]:
    return tuple(
        CompositionRelation(
            relation.left_role,
            relation.right_role,
            tuple(
                space.project(
                    SemanticVector(dict.fromkeys(relation.axes, 1.0)), depth
                ).coordinates
            ),
            relation.weight,
        )
        for relation in rule.relations
    )


def score_relations(
    rule: CompositionRule,
    vectors: Sequence[SemanticVector],
    relations: Sequence[CompositionRelation],
) -> tuple[RelationScore, ...]:
    by_role = {
        slot.role: vector
        for slot, vector in zip(rule.slots, vectors, strict=True)
        if slot.role is not None
    }
    return tuple(
        RelationScore(
            relation,
            by_role[relation.left_role].squared_differences(
                by_role[relation.right_role], relation.axes
            ),
        )
        for relation in relations
    )
