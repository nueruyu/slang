from dataclasses import dataclass

from slang.scoring import ContextFit as ContextFit
from slang.scoring import PatternPool, ResolutionEvidence
from slang.semantic import SemanticFit, SemanticVector


@dataclass(frozen=True)
class PossibilityTrace:
    members: tuple[str, ...]
    representative: str
    score: float
    fine_score: float | None
    context_fit: ContextFit = ContextFit()
    raw_support: float = 0.0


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
    semantic_depth: int


@dataclass(frozen=True)
class ContinuationCandidate:
    concept_id: str
    vector: SemanticVector
    score: float
    pattern_score: float
    context_support: float
    evidence: str | None
    pattern_fit: PatternPool | None = None
    context_fit: ContextFit = ContextFit()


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
    contributors: tuple[tuple[str, int], ...]
    score: float
    importance: float


@dataclass(frozen=True)
class InterpretationTrace:
    position: int
    concept_id: str
    pattern: str
    element: int
    fit: SemanticFit
    depth: int
    sequence_fit: SemanticFit
    support: float
    axes: tuple[str, ...]
    surroundings: SemanticFit
    importance: float = 1.0
    cue_positions: tuple[int, ...] = ()
    completeness: float = 1.0
    connects: bool = False

    @property
    def score(self) -> float:
        return self.support * self.fit.support


@dataclass(frozen=True)
class SenseTrace:
    position: int
    concept_id: str
    levels: tuple[ResolutionEvidence, ...]
    score: float


@dataclass(frozen=True)
class OutputLevel:
    depth: int
    coverage: float
    variance: float


@dataclass(frozen=True)
class OutputDecision:
    rejection: str | None
    margin: float | None = None
    levels: tuple[OutputLevel, ...] = ()


@dataclass(frozen=True)
class Prediction:
    candidates: tuple[ContinuationCandidate, ...]
    decision: OutputDecision
    retrieved: int
    levels: tuple[ResolutionTrace, ...]
    refinements: tuple[RefinementTrace, ...] = ()
    selected_iteration: int = 0
    element_matches: tuple[ElementTrace, ...] = ()
    interpretations: tuple[InterpretationTrace, ...] = ()
    senses: tuple[SenseTrace, ...] = ()
    interpretation_support: float = 0.0
    choices: tuple[tuple[int, str], ...] = ()
    alternatives: tuple["Prediction", ...] = ()

    @property
    def selected(self) -> ContinuationCandidate | None:
        return self.candidates[0] if self.candidates and self.decision.rejection is None else None

    @property
    def evaluated_groups(self) -> int:
        if self.alternatives:
            return sum(item.evaluated_groups for item in self.alternatives)
        if self.refinements:
            return sum(item.evaluated_groups for item in self.refinements)
        return sum(level.evaluated_groups for level in self.levels)
