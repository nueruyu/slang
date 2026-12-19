from collections.abc import Iterable, Sequence
from math import prod
from statistics import fmean


def operation_fit(requirements: Iterable[tuple[float, ...]]) -> float:
    """Each operand must contribute. A missing operand cannot be compensated."""
    return prod(fmean(levels) if levels else 0.0 for levels in requirements)


def compatible_readings(comparisons: Sequence[tuple[float, ...]]) -> tuple[bool, ...]:
    """Avoid treating absent information as a contradiction.

    Only disambiguate when positive evidence exists. Two positive supports
    remain alternatives regardless of the gap between them.
    """
    supported = tuple(all(x > 0 for x in evidence) for evidence in comparisons)
    if any(
        evidence and keep for evidence, keep in zip(comparisons, supported, strict=True)
    ):
        return supported
    return (True,) * len(comparisons)
