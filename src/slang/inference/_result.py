from dataclasses import dataclass

from slang.semantics import SemanticVector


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
class Prediction:
    candidates: tuple[ContinuationCandidate, ...]
    selected: ContinuationCandidate | None
    retrieved: int
    levels: tuple[ResolutionTrace, ...]
