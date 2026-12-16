from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, isfinite

from ._vector import SemanticVector


@dataclass(frozen=True)
class AxisStatistics:
    mean: float
    variance: float
    mass: float
    coverage: float


def axis_statistics(parts: Iterable[tuple[SemanticVector, float]]) -> dict[str, AxisStatistics]:
    """Summarize alternatives conditional on each coordinate being defined."""
    samples: dict[str, list[tuple[float, float]]] = defaultdict(list)
    total = 0.0
    for vector, weight in parts:
        if not isfinite(weight) or weight < 0:
            raise ValueError("Expected finite nonnegative weights")
        if not weight:
            continue
        total += weight
        for axis, value in vector.coordinates.items():
            samples[axis].append((value, weight))

    result = {}
    for axis, values in sorted(samples.items()):
        mass = sum(w for _, w in values)
        mean = fsum(x * w for x, w in values) / mass
        variance = fsum(w * (x - mean) ** 2 for x, w in values) / mass
        result[axis] = AxisStatistics(mean, variance, mass, mass / total)
    return result
