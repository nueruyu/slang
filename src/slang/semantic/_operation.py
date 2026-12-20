"""Semantic operations are bound to grammatical slots by lexical sense."""

from dataclasses import dataclass
from enum import Enum

from ._shape import Shape


class ResultKind(Enum):
    EXPRESSION = "expression"
    STATEMENT = "statement"
    QUERY = "query"
    ROLE = "role"


@dataclass(frozen=True)
class Operation:
    result_kind: ResultKind
    target: int | None = None
    attribute: str | None = None
    operand: int | None = None
    role: str | None = None
    compare_on: str | None = None
    requires: tuple[tuple[int, str], ...] = ()
    requires_source: tuple[tuple[int, str], ...] = ()
    action: str | None = None
    predicate: int | None = None
    transforms: tuple[tuple[str, str], ...] = ()

    def transform(self, action: str) -> str | None:
        return dict(self.transforms).get(action) if self.transforms else action

    def validate(self, shape: Shape, axes: set[str]) -> None:
        writes = {"assign", "include", "remove", "add", "subtract"}
        if not isinstance(self.result_kind, ResultKind):
            raise ValueError("Expected a result kind")
        if self.predicate is not None:
            if (
                self.action
                or self.target is not None
                or self.operand is not None
                or self.role
            ):
                raise ValueError("A predicate provides its own action and operands")
            if self.result_kind not in {ResultKind.EXPRESSION, ResultKind.STATEMENT}:
                raise ValueError("Expected expression or statement")
            if any(a not in writes or b not in writes for a, b in self.transforms):
                raise ValueError("Invalid action mapping")
            if self.result_kind is ResultKind.EXPRESSION and (
                not self.transforms
                or any(b not in {"include", "remove"} for _, b in self.transforms)
            ):
                raise ValueError("Expression requires a set update")
        elif self.transforms or self.compare_on:
            raise ValueError("Missing predicate slot")
        elif self.result_kind is ResultKind.ROLE:
            if (
                self.operand is None
                or not self.role
                or self.action
                or self.target is not None
            ):
                raise ValueError("Expected a role and operand")
        else:
            if self.target is None or not self.attribute:
                raise ValueError("Missing target or attribute")
            if self.result_kind is ResultKind.QUERY:
                if self.action != "read":
                    raise ValueError("Expected a read")
            elif self.action not in writes:
                raise ValueError("Invalid action")
            if self.result_kind is ResultKind.EXPRESSION and (
                self.target != shape.result
                or self.role
                or self.operand is not None
                or self.action not in {"include", "remove"}
            ):
                raise ValueError(
                    "Composition must return its modified target and supply its own value"
                )
        requirements = self.requires + self.requires_source
        for index in (
            self.target,
            self.predicate,
            self.operand,
            *(i for i, _ in requirements),
        ):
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
            *(a for _, a in requirements),
        ):
            if axis is not None and axis not in axes:
                raise ValueError(f"Unknown operation axis {axis}")


@dataclass(frozen=True)
class Binding:
    shape: Shape = Shape("default")
    operation: Operation | None = None
    implicit: bool = False

    def __post_init__(self) -> None:
        if type(self.implicit) is not bool:
            raise ValueError("Expected a boolean implicit flag")
        if self.implicit and not self.shape.slots:
            raise ValueError("An implicit binding needs a slot")
