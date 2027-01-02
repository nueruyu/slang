from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True)
class WeightedStatistics:
    mean: float
    variance: float
    mass: float
    coverage: float


def weighted_statistics(
    values: list[tuple[float, float]], total: float
) -> WeightedStatistics:
    """Moments conditional on the observed subset of a positive total mass."""
    mass = sum(w for _, w in values)
    mean = fsum(x * w for x, w in values) / mass
    variance = fsum(w * (x - mean) ** 2 for x, w in values) / mass
    return WeightedStatistics(mean, variance, mass, mass / total)
