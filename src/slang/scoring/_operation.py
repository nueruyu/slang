from collections.abc import Iterable
from math import prod
from statistics import fmean


def operation_fit(requirements: Iterable[tuple[float, ...]]) -> float:
    """Each operand must contribute. A missing operand cannot be compensated."""
    return prod(fmean(levels) if levels else 0.0 for levels in requirements)
