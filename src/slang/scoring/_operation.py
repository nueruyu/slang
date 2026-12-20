from dataclasses import dataclass
from math import fsum

from slang.semantic import Composition, TurnProjections, branch_affinity


@dataclass(frozen=True)
class Comparison:
    left: str | Composition
    right: str | Composition
    axis: str
    affinity: float

    @classmethod
    def compare(
        cls,
        projections: TurnProjections,
        left: str | Composition,
        right: str | Composition,
        axis: str,
    ) -> "Comparison | None":
        """Measure context without deciding which readings can execute."""
        if isinstance(left, str) and isinstance(right, str):
            score = branch_affinity(projections.space, left, right, axis)
        else:
            score = branch_affinity(
                projections.space,
                projections.vector(left),
                projections.vector(right),
                axis,
            )
        return None if score is None else cls(left, right, axis, score)


def log_score(
    log_prior: float, comparisons: tuple[Comparison, ...], confidence: float
) -> float:
    """Combine each distinct observation once, independent of its derivations."""
    return log_prior + confidence * fsum(c.affinity for c in dict.fromkeys(comparisons))
