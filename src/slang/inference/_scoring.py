from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, log
from statistics import fmean
from types import MappingProxyType

from slang.language import LexicalSense
from slang.semantics import SemanticSpace, SemanticVector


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
class Score:
    lexical_log_prior: float
    semantic_penalty: float
    compatible: bool
    slots: tuple[SlotScore, ...]

    @property
    def total(self) -> float:
        return self.lexical_log_prior - self.semantic_penalty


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
    senses: Sequence[LexicalSense],
    slots: tuple[SlotScore, ...],
    policy: ScoringPolicy,
) -> Score:
    # Coarse and fine errors are correlated features, not independent likelihoods.
    error = sum(
        (1.0 - policy.coarse_weight) * slot.fine_error
        + policy.coarse_weight * slot.coarse_error
        for slot in slots
    )
    return Score(
        lexical_log_prior=sum(log(sense.prior) for sense in senses),
        semantic_penalty=policy.semantic_weight * error,
        compatible=all(slot.fine_error <= policy.max_slot_error for slot in slots),
        slots=slots,
    )
