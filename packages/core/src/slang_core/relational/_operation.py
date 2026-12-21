"""Relational operations on bound slots."""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from ._formula import Formula
from ._shape import Shape


@dataclass(frozen=True)
class Action:
    """An attribute edit separates membership from the scope of replacement."""

    member: str | None = None
    replacement: bool = False

    def edit(self, values, removed, member):
        if not self.edits_member:
            raise ValueError("Expected a membership operation")
        if self.member == "include":
            return values | {member}, removed - {member}
        return values - {member}, removed | {member}

    @property
    def edits_member(self) -> bool:
        return self.member is not None and not self.replacement


ACTIONS = MappingProxyType(
    {
        "clear": Action(replacement=True),
        "assign": Action("include", replacement=True),
        "include": Action("include"),
        "remove": Action("remove"),
        "add": Action(),
        "subtract": Action(),
    }
)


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
    action: str | None = None
    predicate: int | None = None
    transforms: tuple[tuple[str, str], ...] = ()
    compare_role: str | None = None
    formula: Formula | None = None

    def validate(self, shape: Shape, axes: set[str]) -> None:
        writes = ACTIONS.keys()
        if self.result_kind is ResultKind.VERIFY:
            raise ValueError("Verification is a read mode")
        if self.action == "clear" and (self.role or self.operand is not None):
            raise ValueError("Clearing takes no operand")
        if not isinstance(self.result_kind, ResultKind):
            raise ValueError("Expected a result kind")
        if self.formula and (
            self.transforms
            or self.formula.operation != "not"
            or self.formula.left != self.predicate
        ):
            raise ValueError("A predicate formula must negate its own operand")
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
            if any(
                not isinstance(action, str) or action not in writes
                for pair in self.transforms
                for action in pair
            ):
                raise ValueError("Invalid action mapping")
            if (
                self.result_kind is ResultKind.EXPRESSION
                and not self.formula
                and (
                    not self.transforms
                    or any(not ACTIONS[b].edits_member for _, b in self.transforms)
                )
            ):
                raise ValueError("Expression requires a set update")
        elif self.transforms:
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
            if self.target is None or (
                self.result_kind is not ResultKind.EXPRESSION and not self.attribute
            ):
                raise ValueError("Missing target or attribute")
            if self.result_kind is ResultKind.QUERY:
                if self.action != "read":
                    raise ValueError("Expected a read")
            elif self.action not in writes:
                raise ValueError("Invalid action")
            if self.result_kind is ResultKind.EXPRESSION and (
                self.target != shape.result
                or self.attribute is not None
                or self.role
                or self.operand is not None
                or not ACTIONS[self.action].edits_member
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


def compose_action(kind: str, operations: tuple[Operation, ...]) -> str | None:
    """Apply maps to membership while preserving the scope of a positive edit.

    A direct mapping of a whole action replaces its scope too. Membership
    maps change only the predicate, even when several wrappers intervene.
    """
    scope = None
    for op in operations:
        if op.formula:
            action = ACTIONS.get(kind)
            if not action or not action.member:
                return None
            if action.replacement:
                scope = kind
            strength = 1 if action.member == "include" else -1
            value = op.formula.evaluate(lambda _: strength, lambda x: -x, None)
            kind = "include" if value > 0 else "remove"
            continue
        if not op.transforms:
            continue
        mapping = dict(op.transforms)
        action = ACTIONS.get(kind)
        if action and action.replacement:
            scope = None if kind in mapping else kind
            if scope:
                kind = action.member
        kind = mapping.get(kind)
        if kind is None:
            return None
        if not ACTIONS[kind].edits_member:
            scope = None
    return scope if scope and ACTIONS[scope].member == kind else kind
