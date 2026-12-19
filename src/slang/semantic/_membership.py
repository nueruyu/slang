from ._space import SemanticSpace


def membership(space: SemanticSpace, concept: str, axis: str) -> tuple[float, ...]:
    """Only resolutions that actually express the requested axis contribute."""
    levels = space.abstraction_levels(space.concepts[concept].vector)
    return tuple(level.coordinates[axis] for level in levels if axis in level.coordinates)
