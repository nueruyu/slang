from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class Concept:
    """A named meaning whose vector references other concepts by ID."""

    id: str
    vector: SemanticVector
    description: str = ""
    specificity: float | None = None
    slot_count: int | None = None
    parent: str | None = None

    def __post_init__(self) -> None:
        if self.parent is not None and (not isinstance(self.parent, str) or not self.parent):
            raise ValueError("Expected a single parent concept ID")
        if self.slot_count is not None and (
            type(self.slot_count) is not int or self.slot_count < 0
        ):
            raise ValueError("Slot count must be a nonnegative integer")
        if self.specificity is not None and not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")
