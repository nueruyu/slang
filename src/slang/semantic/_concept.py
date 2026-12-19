from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class Concept:
    """A named meaning whose vector references other concepts by ID."""

    id: str
    vector: SemanticVector
    description: str = ""
    specificity: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector", self.vector.sparse())
        if self.specificity is not None and not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")
