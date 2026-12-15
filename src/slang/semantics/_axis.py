from dataclasses import dataclass

from ._vector import SemanticVector


@dataclass(frozen=True)
class Axis:
    id: str
    description: str
    vector: SemanticVector
    specificity: float | None = None

    def __post_init__(self) -> None:
        if self.specificity is not None and not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")
