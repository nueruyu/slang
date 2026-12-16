from dataclasses import dataclass

from slang.semantic import SemanticFit, specificity_factor


@dataclass(frozen=True)
class PatternEvidence:
    """Retain the winning alignment, with link fit separate from semantic cues."""

    pattern: str
    cues: SemanticFit
    target: SemanticFit
    structural_fit: SemanticFit
    strength: float
    prior: float

    @property
    def score(self) -> float:
        support = sequence_support(self.strength, self.structural_fit, self.prior, self.cues)
        return support * self.target.support


def sequence_support(strength: float, fit: SemanticFit, prior: float, cues: SemanticFit) -> float:
    # Structural links supply no semantic specificity.
    return strength * fit.score * prior * specificity_factor(cues.specificity)


def option_support(fit: SemanticFit, prior: float, *, weighted: bool) -> float:
    return fit.score * (fit.specificity if weighted else 1.0) * prior


def continuation_score(pattern: float, grounding: float) -> float:
    return pattern * (1 + grounding) / 2


def refine(
    estimate: float, detail: float, weight: float,
    coarse_information: float = 1.0, fine_information: float = 1.0,
) -> float:
    """Normalize the policy prior by the information at each resolution."""
    coarse = (1 - weight) * coarse_information
    fine = weight * fine_information
    if coarse + fine == 0:
        return (1 - weight) * estimate + weight * detail
    return (coarse * estimate + fine * detail) / (coarse + fine)


def revised_strength(prior: float, support: float, best: float, weight: float) -> float:
    """Apply the absolute gap once to the immutable prior."""
    return prior * (1 - weight * (best - support))
