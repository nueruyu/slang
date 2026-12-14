from dataclasses import dataclass

from slang.semantics import SemanticVector


@dataclass(frozen=True)
class PossibilityTrace:
    evidence: tuple[str, ...]
    representative: str
    similarity: float
    fine_similarity: float | None


@dataclass(frozen=True)
class ResolutionTrace:
    depth: int
    axes: tuple[str, ...]
    temporal_spans: tuple[tuple[int, int], ...]
    possibility_counts: tuple[int, ...]
    evaluated_groups: int
    retained: tuple[PossibilityTrace, ...]


@dataclass(frozen=True)
class ContinuationCandidate:
    concept_id: str
    vector: SemanticVector
    score: float
    evidence: str


@dataclass(frozen=True)
class Prediction:
    candidates: tuple[ContinuationCandidate, ...]
    selected: ContinuationCandidate | None
    retrieved: int
    levels: tuple[ResolutionTrace, ...]
