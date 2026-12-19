from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Slot:
    side: str
    shape: str
    optional: bool = False
    share_target: bool = False

    def __post_init__(self) -> None:
        if self.side not in ("before", "after", "either"):
            raise ValueError("Expected before, after or either")
        if type(self.optional) is not bool or type(self.share_target) is not bool:
            raise ValueError("Expected boolean slot flags")
        if not self.shape:
            raise ValueError("Missing grammatical shape")


@dataclass(frozen=True)
class Shape:
    id: str
    parent: Shape | None = None
    declared_slots: tuple[Slot, ...] | None = None
    result: int | str | None = None
    slots: tuple[Slot, ...] = field(init=False)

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

    def accepts(self, name: str) -> bool:
        return self.id == name or (
            self.parent is not None and self.parent.accepts(name)
        )
