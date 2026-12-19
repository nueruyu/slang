from dataclasses import dataclass

from ._shape import Shape
from ._vector import SemanticVector


@dataclass(frozen=True)
class Concept:
    """A named meaning whose vector references other concepts by ID."""

    id: str
    vector: SemanticVector
    description: str = ""
    specificity: float | None = None
    shape: Shape = Shape("default")

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector", self.vector.sparse())
        if not isinstance(self.shape, Shape):
            raise ValueError("Expected a single shape")
        if self.specificity is not None and not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")
