from dataclasses import dataclass

from slang.semantics import SemanticExpression, SemanticVector

from ._multiscale_trace import MultiscaleLevelTrace
from ._scoring import Score


@dataclass(frozen=True)
class Candidate:
    rule_id: str
    senses: tuple[str, ...]
    expression: SemanticExpression
    score: Score
    vector: SemanticVector | None = None


@dataclass(frozen=True)
class LodSelection:
    rule_id: str
    members: tuple[tuple[str, ...], ...]
    vectors: tuple[SemanticVector, ...]
    score: Score


@dataclass(frozen=True)
class LodLevelTrace:
    depth: int
    evaluated: int
    retained: tuple[LodSelection, ...]


@dataclass(frozen=True)
class InferenceResult:
    candidates: tuple[Candidate, ...]
    selected: Candidate | None
    unrecognized_words: tuple[str, ...] = ()
    reference_candidate_count: int = 0
    lod_levels: tuple[LodLevelTrace, ...] = ()
    multiscale_levels: tuple[MultiscaleLevelTrace, ...] = ()

    @property
    def evaluated_combinations(self) -> int:
        if self.multiscale_levels:
            return sum(level.pair_evaluations for level in self.multiscale_levels)
        return len(self.candidates) + sum(level.evaluated for level in self.lod_levels)

    @property
    def pruned(self) -> bool:
        return any(level.pruned for level in self.multiscale_levels) or any(
            level.evaluated > len(level.retained) for level in self.lod_levels
        )
