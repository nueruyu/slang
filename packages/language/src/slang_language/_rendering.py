"""Realize evaluated concepts using the supplied lexicon."""


def render(knowledge, result, *, fallback=None):
    """Realize the chosen concepts or supply presentation text for abstention."""
    if result.termination != "end":
        if fallback is not None:
            return fallback
        return knowledge.lexicon.realize(knowledge.unknown_response)
    return " ".join(knowledge.lexicon.realize(key) for key in result.concepts) or None
