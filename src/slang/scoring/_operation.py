from collections.abc import Sequence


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
