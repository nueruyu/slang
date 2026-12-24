from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticFit:
    """Signed overlap relative to the full request."""

    score: float
    specificity: float = 1.0

    def __post_init__(self) -> None:
        if not -1 <= self.score <= 1:
            raise ValueError("Score must be in [-1, 1]")
        if not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")

    @property
    def contribution(self) -> float:
        return self.score * self.specificity
