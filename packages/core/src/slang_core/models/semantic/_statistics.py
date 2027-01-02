from collections import defaultdict
from collections.abc import Iterable
from math import isfinite

from slang_core.models.common import WeightedStatistics as AxisStatistics
from slang_core.models.common import weighted_statistics
from slang_core.models.semantic._vector import SemanticVector


def axis_statistics(
    parts: Iterable[tuple[SemanticVector, float]],
) -> dict[str, AxisStatistics]:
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

    return {
        axis: weighted_statistics(values, total)
        for axis, values in sorted(samples.items())
    }
