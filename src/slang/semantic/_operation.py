"""Semantic operations are bound to grammatical slots by lexical sense."""

from dataclasses import dataclass

from ._shape import Shape


@dataclass(frozen=True)
class Operation:
    kind: str
    target: int | None = None
    attribute: str | None = None
    operand: int | None = None
    role: str | None = None
    compare_on: str | None = None
    requires: tuple[tuple[int, str], ...] = ()
    requires_source: tuple[tuple[int, str], ...] = ()

    def validate(self, shape: Shape, axes: set[str]) -> None:
        binary = {"assign", "add", "subtract"}
        if self.kind not in binary | {"bind", "redirect", "apply", "read", "negate"}:
            raise ValueError(f"Unknown operation {self.kind}")
        if self.kind in binary | {"read"} and self.target is None:
            raise ValueError("Operation needs a target")
        if self.kind in binary | {"read", "redirect"} and not self.attribute:
            raise ValueError("Missing attribute")
        if (
            self.kind in {"bind", "redirect", "apply", "negate"}
            and self.operand is None
        ):
            raise ValueError("Missing operand")
        if self.kind in {"bind", "negate"} and not self.role:
            raise ValueError("Missing role")
        if self.compare_on is not None and self.kind != "redirect":
            raise ValueError("Expected a relation with two operands")
        requirements = self.requires + self.requires_source
        for index in (self.target, self.operand, *(i for i, _ in requirements)):
            if index is not None and (
                type(index) is not int or not 0 <= index < shape.slot_count
            ):
                raise ValueError("Invalid operation slot")
        if self.kind in {"apply", "redirect", "negate"}:
            predicates = {i for i, slot in enumerate(shape.slots) if slot.share_target}
            if predicates and self.operand not in predicates:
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
