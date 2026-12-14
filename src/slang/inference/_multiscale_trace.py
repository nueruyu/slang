from dataclasses import dataclass

from slang.semantics import SemanticVector


@dataclass(frozen=True)
class PossibilityTrace:
    vector: SemanticVector
    senses: tuple[str, ...]
    inside_score: float
    outside_score: float | None
    member_count: int
    child_groups: tuple[tuple[int, ...], ...]
    fine_score: float | None = None
    local_score: float = 0.0
    background_bonus: float = 0.0
    background_id: str | None = None
    member_senses: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class TemporalSpanTrace:
    start: int
    stop: int
    children: tuple[int, ...]
    evaluated: int
    discarded_groups: int
    groups: tuple[PossibilityTrace, ...]


@dataclass(frozen=True)
class MultiscaleLevelTrace:
    rule_id: str
    depth: int
    axes: tuple[str, ...]
    background_ids: tuple[str, ...]
    spans: tuple[TemporalSpanTrace, ...]
    attempt: int = 1

    @property
    def pair_evaluations(self) -> int:
        return sum(span.evaluated for span in self.spans if span.children)

    @property
    def leaf_evaluations(self) -> int:
        return sum(span.evaluated for span in self.spans if not span.children)

    @property
    def pruned(self) -> bool:
        return any(span.discarded_groups > 0 for span in self.spans)
