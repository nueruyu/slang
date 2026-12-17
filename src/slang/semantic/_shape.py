from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Shape:
    """Shared connection structure. Resolve an inherited count once per shape."""

    id: str
    parent: Shape | None = None
    declared_slots: int | None = None
    slot_count: int = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Expected a nonempty shape ID")
        if self.parent is not None and not isinstance(self.parent, Shape):
            raise ValueError("Expected a single parent shape")
        count = self.declared_slots
        if count is None:
            count = self.parent.slot_count if self.parent else 0
        if type(count) is not int or count < 0:
            raise ValueError("Slot count must be a nonnegative integer")
        object.__setattr__(self, "slot_count", count)
