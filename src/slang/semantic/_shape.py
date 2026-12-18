from __future__ import annotations

from dataclasses import dataclass, field

from ._vector import SemanticVector


@dataclass(frozen=True)
class Slot:
    """A structural constraint and optional semantic evidence at the shape's depth."""

    side: str
    shape: str | None = None
    requires: SemanticVector | None = None
    optional: bool = False
    share_target: bool = False
    importance: float = 1.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.side not in ("before", "after", "either"):
            raise ValueError("Expected before, after or either")
        if type(self.optional) is not bool or type(self.share_target) is not bool:
            raise ValueError("Expected boolean slot flags")
        if self.shape is None and self.requires is None:
            raise ValueError("A slot requires a shape or semantic constraint")
        if any(
            type(w) not in (int, float) or not 0 < w <= 1
            for w in (self.weight, self.importance)
        ):
            raise ValueError("Slot weights must be in (0, 1]")

    def accepts_vector(self, vector: SemanticVector) -> bool:
        if self.requires is None:
            return True
        return all(
            axis in vector.coordinates
            and (
                vector.coordinates[axis] > 0
                if value > 0
                else vector.coordinates[axis] == value
            )
            for axis, value in self.requires.coordinates.items()
        )


@dataclass(frozen=True)
class Shape:
    id: str
    parent: Shape | None = None
    declared_slots: tuple[Slot, ...] | None = None
    result: int | str | None = None
    anchor: SemanticVector | None = None
    depth: int = 0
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
        if type(self.depth) is not int or self.depth < 0:
            raise ValueError("Expected nonnegative depth")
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
