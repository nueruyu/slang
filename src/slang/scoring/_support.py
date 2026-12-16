from slang.semantic import SemanticFit


def sequence_support(strength: float, fit: SemanticFit, prior: float) -> float:
    return strength * fit.score * prior


def option_support(fit: SemanticFit, prior: float, *, weighted: bool) -> float:
    return fit.score * (fit.specificity if weighted else 1.0) * prior


def continuation_score(pattern: float, grounding: float) -> float:
    return pattern * (1 + grounding) / 2


def refine(estimate: float, detail: float, weight: float) -> float:
    return (1 - weight) * estimate + weight * detail


def revised_strength(prior: float, support: float, best: float, weight: float) -> float:
    """Apply the absolute gap once to the immutable prior."""
    return prior * (1 - weight * (best - support))


def interpretation_support(score: float, surroundings: SemanticFit) -> float:
    return score * surroundings.specificity
