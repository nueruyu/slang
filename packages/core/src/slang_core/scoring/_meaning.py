"""Compare projected roles without feeding relevance back into arithmetic."""

from math import fsum

from slang_core.semantic import Meaning, SemanticSpace


def meaning_affinity(space: SemanticSpace, left: Meaning, right: Meaning) -> float:
    """Weighted Dice over aligned coordinates, counting each role and axis once."""

    def mass(meaning):
        return fsum(
            space.weights[axis] * value
            for (_, axis), (_, value) in meaning.coordinates.items()
        )

    total = mass(left) + mass(right)
    return 2 * mass(left.combine(right, "and")) / total if total else 0.0
