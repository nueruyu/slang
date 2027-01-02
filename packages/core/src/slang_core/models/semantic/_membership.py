from slang_core.models.semantic._space import SemanticSpace


def membership(space: SemanticSpace, concept: str, axis: str) -> tuple[float, ...]:
    """Only resolutions that actually express the requested axis contribute."""
    return tuple(value for _, value in membership_levels(space, concept, axis))


def membership_levels(
    space: SemanticSpace, concept: str, axis: str
) -> tuple[tuple[int, float], ...]:
    return space.observations(concept, axis)
