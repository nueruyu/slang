"""Compare projected roles without feeding relevance back into arithmetic."""

from collections import Counter
from math import fsum

from slang_core.semantic import Meaning, SemanticSpace


def meaning_affinity(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    """Weighted Dice over corresponding roles and resolutions."""
    common = left.combine(right, "and")
    # A diamond hierarchy may expose the same axis at several depths.
    # Use the same divisor for both operands and their intersection.
    counts = Counter()
    for depth in range(max(len(left.levels), len(right.levels))):
        counts.update(
            {
                (path, axis)
                for meaning in (left, right)
                if depth < len(meaning.levels)
                for path, vector in meaning.levels[depth].items()
                for axis in vector.coordinates
            }
        )

    def mass(meaning):
        return fsum(
            space.weights[axis] * value / counts[path, axis]
            for level in meaning.levels
            for path, vector in level.items()
            for axis, value in vector.coordinates.items()
        )

    total = mass(left) + mass(right)
    return 2 * mass(common) / total if total else 0.0
