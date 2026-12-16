from dataclasses import dataclass
from typing import Literal

from slang.semantics import SemanticVector, TemporalFit


@dataclass(frozen=True)
class PossibilityTrace:
    members: tuple[str, ...]
    representative: str
    score: float
    fine_score: float | None


@dataclass(frozen=True)
class ResolutionTrace:
    depth: int
    axes: tuple[str, ...]
    temporal_clusters: tuple[tuple[int, ...], ...]
    context_support: tuple[float, ...]
    active_clusters: tuple[int, ...]
    possibility_counts: tuple[int, ...]
    evaluated_groups: int
    retained: tuple[PossibilityTrace, ...]


@dataclass(frozen=True)
class ContinuationCandidate:
    concept_id: str
    vector: SemanticVector
    score: float
    pattern_score: float
    context_support: float
    evidence: str | None


@dataclass(frozen=True)
class MergeTrace:
    depth: int
    left: tuple[int, ...]
    right: tuple[int, ...]
    estimate: float
    score: float
    detailed_score: float


@dataclass(frozen=True)
class RefinementTrace:
    iteration: int
    temporal_clusters: tuple[tuple[tuple[int, ...], ...], ...]
    proposed_merges: int
    merges: tuple[MergeTrace, ...]
    best_score: float
    structural_score: float
    evaluated_groups: int
    option_updates: int


@dataclass(frozen=True)
class ElementTrace:
    position: int
    concept_id: str
    pattern: str
    element: int
    score: float
    importance: float


@dataclass(frozen=True)
class InterpretationTrace:
    position: int
    concept_id: str
    pattern: str
    element: int
    fit: TemporalFit
    depth: int
    sequence_fit: TemporalFit
    support: float
    axes: tuple[str, ...]

    @property
    def score(self) -> float:
        # Other elements establish applicability. A poorly matching element
        # remains negative even when its surrounding cues match perfectly.
        return self.support * self.fit.score


@dataclass(frozen=True)
class InputIssue:
    position: int
    reason: Literal["unsupported", "ambiguous"]
    axes: tuple[str, ...]
    alternatives: tuple[str, ...]


@dataclass(frozen=True)
class Prediction:
    candidates: tuple[ContinuationCandidate, ...]
    selected: ContinuationCandidate | None
    retrieved: int
    levels: tuple[ResolutionTrace, ...]
    refinements: tuple[RefinementTrace, ...] = ()
    selected_iteration: int = 0
    element_matches: tuple[ElementTrace, ...] = ()
    interpretations: tuple[InterpretationTrace, ...] = ()
    input_issues: tuple[InputIssue, ...] = ()
    alternatives: tuple[tuple[int, str, str | None], ...] = ()

    @property
    def input_issue(self) -> InputIssue | None:
        return self.input_issues[0] if self.input_issues else None

    @property
    def evaluated_groups(self) -> int:
        if self.refinements:
            return sum(item.evaluated_groups for item in self.refinements)
        return sum(level.evaluated_groups for level in self.levels)
