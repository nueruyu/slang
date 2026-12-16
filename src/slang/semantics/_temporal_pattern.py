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
class TemporalSequence:
    """Ordered elements with a common range of gaps between successive matches."""

    id: str
    depth: int
    elements: tuple[TemporalElement, ...]
    min_distance: int
    max_distance: int
    weight: float
    shared_axes: tuple[str, ...] = ()
    cross_boundary: bool = False

    def __post_init__(self) -> None:
        if not self.id or self.depth < 0 or len(self.elements) < 2:
            raise ValueError(
                "Expected an ID, nonnegative depth and at least two elements"
            )
        if not 1 <= self.min_distance <= self.max_distance or not 0 < self.weight <= 1:
            raise ValueError("Invalid temporal distance or weight")
        if not isinstance(self.cross_boundary, bool):
            raise ValueError("cross_boundary must be a boolean")
        if len(set(self.shared_axes)) != len(self.shared_axes):
            raise ValueError("Shared axes must be unique")

    def validate(self, space: SemanticSpace) -> None:
        for element in self.elements:
            space.validate(element.vector)
        space.validate(SemanticVector(dict.fromkeys(self.shared_axes, 1.0)))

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
            self.min_distance,
            self.max_distance,
            self.weight,
            tuple(
                space.project(
                    SemanticVector(dict.fromkeys(self.shared_axes, 1)), hops
                ).coordinates
            ),
            self.cross_boundary,
        )
