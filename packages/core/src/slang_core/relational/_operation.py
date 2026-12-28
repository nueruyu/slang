"""Relational operations on bound slots."""

from dataclasses import dataclass
from enum import Enum

from slang_core.common import Formula, formula, variables

from ._shape import Shape


class ResultKind(Enum):
    EXPRESSION = "expression"
    STATEMENT = "statement"
    QUERY = "query"
    VERIFY = "verify"
    ROLE = "relation"


@dataclass(frozen=True)
class Operation:
    result_kind: ResultKind
    target: int | None = None
    attribute: str | None = None
    operand: int | None = None
    role: str | None = None
    compare_on: str | None = None
    action: Formula | None = None
    predicate: int | None = None
    compare_role: str | None = None
    transform: Formula | None = None

    def validate(self, shape: Shape, axes: set[str]) -> None:
        if self.result_kind is ResultKind.VERIFY:
            raise ValueError("Verification is a read mode")
        if self.action is not None and self.result_kind is not ResultKind.QUERY:
            expr = formula(self.action)
            names = variables(expr)
            if not names or not (
                names <= {"left", "right"} or names <= {"current", "input"}
            ):
                raise ValueError("Expected a single vector space per expression")
            if self.result_kind is ResultKind.EXPRESSION and "input" not in names:
                raise ValueError("Composition requires an input")
        if self.transform is not None:
            if (
                self.predicate is None
                or variables(self.transform) != {"input"}
                or self.action is None
            ):
                raise ValueError("Expected a predicate operand transform")
        if not isinstance(self.result_kind, ResultKind):
            raise ValueError("Expected a result kind")
        if self.predicate is not None:
            if self.target is not None or self.operand is not None or self.role:
                raise ValueError("A predicate provides its own action and operands")
            if self.result_kind not in {ResultKind.EXPRESSION, ResultKind.STATEMENT}:
                raise ValueError("Expected expression or statement")
            if self.result_kind is ResultKind.EXPRESSION and self.action is None:
                raise ValueError("Missing predicate expression")
        elif self.result_kind is ResultKind.ROLE:
            if (
                self.operand is None
                or not self.role
                or self.action
                or self.target is not None
            ):
                raise ValueError("Expected a role and operand")
        else:
            if self.target is None or (
                self.result_kind is not ResultKind.EXPRESSION and not self.attribute
            ):
                raise ValueError("Missing target or attribute")
            if self.result_kind is ResultKind.QUERY:
                if self.action != "read":
                    raise ValueError("Expected a read")
            elif self.action is None:
                raise ValueError("Invalid action")
            if self.result_kind is ResultKind.EXPRESSION and (
                self.target != shape.result
                or self.attribute is not None
                or self.role
                or self.operand is not None
            ):
                raise ValueError(
                    "Composition must apply source attributes to its result slot"
                )
        for index in (self.target, self.predicate, self.operand):
            if index is not None and (
                type(index) is not int or not 0 <= index < shape.slot_count
            ):
                raise ValueError("Invalid operation slot")
        if self.predicate is not None:
            predicates = {i for i, slot in enumerate(shape.slots) if slot.share_target}
            if self.predicate not in predicates:
                raise ValueError(
                    "Predicate operation must select a shared predicate slot"
                )
        for axis in (
            self.attribute,
            self.role,
            self.compare_on,
            self.compare_role,
        ):
            if axis is not None and axis not in axes:
                raise ValueError(f"Unknown operation axis {axis}")
