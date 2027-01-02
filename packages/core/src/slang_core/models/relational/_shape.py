from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from slang_core.models.relational._operation import Operation


from slang_core.models.relational._slot import Slot


@dataclass(frozen=True)
class Shape:
    id: str
    parent: Shape | None = None
    declared_slots: tuple[Slot, ...] | None = None
    result: int | str | None = None
    slots: tuple[Slot, ...] = field(init=False)
    implicit: bool = False

    @cached_property
    def operations(self) -> tuple[Operation, ...]:
        return tuple(slot.effect for slot in self.slots if slot.effect)

    def with_effect(self, operation: Operation) -> Shape:
        index = next(
            i
            for i in (operation.target, operation.predicate, operation.operand)
            if i is not None
        )
        if type(index) is not int or not 0 <= index < self.slot_count:
            raise ValueError("Invalid operation slot")
        return replace(
            self,
            declared_slots=tuple(
                replace(slot, effect=operation) if i == index else slot
                for i, slot in enumerate(self.slots)
            ),
        )

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Expected a nonempty shape ID")
        if self.parent is not None and not isinstance(self.parent, Shape):
            raise ValueError("Expected a single parent shape")
        slots = self.declared_slots
        if slots is None:
            slots = self.parent.slots if self.parent else ()
            if self.parent and self.result is None:
                object.__setattr__(self, "result", self.parent.result)
        if not isinstance(slots, tuple) or not all(isinstance(s, Slot) for s in slots):
            raise ValueError("Expected a tuple of slots")
        if type(self.implicit) is not bool or (self.implicit and not slots):
            raise ValueError("An implicit shape needs a slot")
        object.__setattr__(self, "slots", slots)
        for index, slot in enumerate(slots):
            if slot.share_target and (
                type(self.result) is not int or index == self.result
            ):
                raise ValueError("A shared target needs a different result slot")
        if self.result is not None and not isinstance(self.result, str):
            if type(self.result) is not int or not 0 <= self.result < len(slots):
                raise ValueError("Invalid result slot")
            if slots[self.result].optional:
                raise ValueError("Result slot must be required")

    @property
    def slot_count(self) -> int:
        return len(self.slots)

    @cached_property
    def accepted_shapes(self) -> frozenset[str]:
        return frozenset({self.id}) | (
            self.parent.accepted_shapes if self.parent else frozenset()
        )

    def accepts(self, name: str) -> bool:
        return name in self.accepted_shapes
