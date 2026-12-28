from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticFit:
    """Agreement conditional on known evidence, and its coverage."""

    agreement: float | None
    coverage: float
    specificity: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")
        if not 0 <= self.coverage <= 1 or (self.agreement is None) != (
            self.coverage == 0
        ):
            raise ValueError("Agreement requires nonzero coverage in (0, 1]")
        if self.agreement is not None and not -1 <= self.agreement <= 1:
            raise ValueError("Semantic agreement must be in [-1, 1]")

    @property
    def score(self) -> float:
        return (self.agreement or 0.0) * self.coverage

    @property
    def contribution(self) -> float:
        return self.score * self.specificity
