from math import fsum

from slang_core.models.semantic import Comparison


def log_score(
    log_prior: float, comparisons: tuple[Comparison, ...], confidence: float
) -> float:
    """Combine each distinct observation once, independent of its derivations."""
    return log_prior + confidence * fsum(
        c.contribution for c in dict.fromkeys(comparisons)
    )
