"""Ordered local alignment within a single fixed lexical interpretation."""

from dataclasses import dataclass, replace

from slang.semantic import SemanticFit

# Unit cost is one missing, full-weight node. Insertion leaves both endpoints intact.
NOISE_COST = 0.05


@dataclass(frozen=True)
class Observation:
    position: int
    fit: SemanticFit
    prior: float
    weight: float


@dataclass(frozen=True)
class AlignmentPath:
    """Context on one side of a focal node. The focal node never votes for itself."""

    observations: tuple[Observation, ...] = ()
    missing: float = 0.0
    noise: int = 0
    merit: float = 0.0

    def match(self, item: Observation) -> "AlignmentPath":
        return replace(
            self,
            observations=(*self.observations, item),
            merit=self.merit + item.fit.score * item.weight * item.prior,
        )

    def omit(self, weight: float) -> "AlignmentPath":
        return replace(self, missing=self.missing + weight, merit=self.merit - weight)

    def skip(self) -> "AlignmentPath":
        if not self.observations:
            return self
        return replace(self, noise=self.noise + 1, merit=self.merit - NOISE_COST)


@dataclass(frozen=True)
class Alignment:
    index: int
    position: int
    observations: tuple[Observation, ...]
    missing: float
    noise: int

    @property
    def positions(self) -> tuple[int, ...]:
        return tuple(sorted((self.position, *(o.position for o in self.observations))))
