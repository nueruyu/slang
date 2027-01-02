"""Interpretation data and the completed relation-stage contract."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

from slang_core.models.relational import ResultKind
from slang_core.models.relational._bound_operation import BoundOperation
from slang_core.models.relational._formation import Formation
from slang_core.models.relational._writes import _compatible_writes
from slang_core.models.semantic import Comparison, Composition

if TYPE_CHECKING:
    from slang_core.models.memory import OwnershipContext
    from slang_core.models.relational._requirements import OperandRequirement


@dataclass(frozen=True)
class Interpretation:
    formation: Formation | None
    operations: tuple[BoundOperation, ...]
    conflicts: frozenset[str]
    comparisons: tuple[Comparison, ...] = ()
    expression: Composition | frozenset[BoundOperation] | None = None
    expectations: tuple[BoundOperation, ...] = ()

    verifying: bool = field(default=False, kw_only=True)
    requirements: tuple[OperandRequirement, ...] = field(default=(), kw_only=True)
    recognition_log_weight: float = field(default=0.0, kw_only=True)
    inferred_attributes: frozenset[OperandRequirement] = field(
        default=frozenset(), kw_only=True
    )

    @classmethod
    def of(cls, *operations: BoundOperation) -> "Interpretation":
        conflicts = set()
        checked = _compatible_writes(operations, conflicts)
        return cls(None, checked, frozenset(conflicts))

    @property
    def log_prior(self) -> float:
        return (
            self.formation.log_prior if self.formation else 0.0
        ) + self.recognition_log_weight

    @property
    def result_kind(self) -> ResultKind:
        if self.verifying:
            return ResultKind.VERIFY
        if any(e.kind == "read" for e in self.operations):
            return ResultKind.QUERY
        return ResultKind.STATEMENT if self.operations else ResultKind.EXPRESSION

    @property
    def viable(self) -> bool:
        return not self.conflicts


@dataclass(frozen=True)
class EvaluatedInterpretation(Interpretation):
    """Relation weights and ownership are complete; meaning execution may begin."""

    ownership_context: OwnershipContext | None = field(default=None, kw_only=True)

    @classmethod
    def prepare(cls, reading, context=None):
        return cls(
            **{f.name: getattr(reading, f.name) for f in fields(Interpretation)},
            ownership_context=context,
        )
