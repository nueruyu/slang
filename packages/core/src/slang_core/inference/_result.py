"""Evaluated results returned by inference."""

from dataclasses import dataclass
from math import exp

from slang_core.inference.ports._concept_store import ConceptStore
from slang_core.models.memory import Address, Patch, Values
from slang_core.models.possibility import Support
from slang_core.models.possibility._interpretation import Interpretation
from slang_core.models.relational._bound_operation import BoundOperation


@dataclass(frozen=True)
class AnswerCandidate:
    value: Values
    log_weight: float
    attribute: Address | None = None

    @property
    def weight(self) -> float:
        return exp(self.log_weight)


@dataclass(frozen=True)
class VerificationCandidate:
    reading: Interpretation
    log_weight: float

    @property
    def weight(self):
        return exp(self.log_weight)


@dataclass(frozen=True)
class Execution:
    readings: tuple[Interpretation, ...]
    committed: Patch = frozenset()
    answer: Values = None
    query: bool = False
    unresolved: bool = False
    candidates: tuple[AnswerCandidate, ...] = ()
    duplicate: bool = False
    published: bool = False
    verification: tuple[float, ...] = ()
    proposed: tuple[tuple[BoundOperation, ...], ...] = ()
    exhaustive: bool = True


@dataclass(frozen=True)
class WorldCandidate:
    before: Patch
    changes: Patch
    support: Support

    @property
    def log_weight(self):
        return self.support.log_weight

    @property
    def facts(self):
        return frozenset((dict(self.before) | dict(self.changes)).items())


@dataclass(frozen=True)
class InferenceResult:
    relation_complete: bool
    meaning_complete: bool
    readings: tuple[Interpretation, ...]
    execution: Execution | None
    worlds: tuple[WorldCandidate, ...] = ()
    heap: ConceptStore | None = None
    answers: tuple[AnswerCandidate, ...] = ()
    weights_complete: bool = False
    verifications: tuple[VerificationCandidate, ...] = ()
    steps: int = 0
