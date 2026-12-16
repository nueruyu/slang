from dataclasses import dataclass

from ._space import SemanticSpace
from ._vector import SemanticVector


@dataclass(frozen=True)
class TemporalElement:
    vector: SemanticVector
    importance: float = 1.0

    def __post_init__(self) -> None:
        if not any(self.vector.coordinates.values()):
            raise ValueError("Temporal elements require positive coordinates")
        if not 0 < self.importance <= 1:
            raise ValueError("Importance must be in (0, 1]")


@dataclass(frozen=True)
class TemporalLink:
    min_distance: int
    max_distance: int
    weight: float
    importance: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.importance <= 1:
            raise ValueError("Link importance must be in (0, 1]")
        if not 1 <= self.min_distance <= self.max_distance or not 0 < self.weight <= 1:
            raise ValueError("Invalid temporal distance or weight")


@dataclass(frozen=True)
class TemporalSequence:
    """An ordered path with one directed link between successive elements."""

    id: str
    depth: int
    elements: tuple[TemporalElement, ...]
    links: tuple[TemporalLink, ...]

    def __post_init__(self) -> None:
        if not self.id or self.depth < 0 or len(self.elements) < 2:
            raise ValueError("Expected an ID, nonnegative depth and at least two elements")
        if len(self.links) != len(self.elements) - 1:
            raise ValueError("Expected one link per consecutive pair")

    def validate(self, space: SemanticSpace) -> None:
        for element in self.elements:
            space.validate(element.vector)

    def at_depth(self, space: SemanticSpace, depth: int) -> "TemporalSequence":
        if depth <= self.depth:
            return self
        hops = depth - self.depth
        return TemporalSequence(
            self.id,
            depth,
            tuple(
                TemporalElement(space.project(e.vector, hops), e.importance)
                for e in self.elements
            ),
            self.links,
        )
