from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class Concept:
    """A named meaning whose vector references other concepts by ID."""

    id: str
    vector: SemanticVector
    description: str = ""
    specificity: float | None = None
    slot_count: int = 0

    def __post_init__(self) -> None:
        if type(self.slot_count) is not int or self.slot_count < 0:
            raise ValueError("Slot count must be a nonnegative integer")
        if self.specificity is not None and not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")

