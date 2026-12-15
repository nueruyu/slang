from dataclasses import dataclass
from math import isfinite

from ._space import SemanticSpace
from ._vector import SemanticVector


@dataclass(frozen=True)
class TemporalPattern:
    """A graded association between abstract semantic properties in time."""

    id: str
    depth: int
    before: SemanticVector
    after: SemanticVector
    min_distance: int
    max_distance: int
    weight: float
    shared_axes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or self.depth < 0:
            raise ValueError("A temporal pattern requires an ID and nonnegative depth")
        if not 1 <= self.min_distance <= self.max_distance:
            raise ValueError("Invalid temporal distance range")
        if not isfinite(self.weight) or not 0 < self.weight <= 1:
            raise ValueError("Temporal pattern weight must be in (0, 1]")
        if not any(self.before.coordinates.values()) or not any(self.after.coordinates.values()):
            raise ValueError("Temporal endpoints require positive semantic coordinates")
        if len(set(self.shared_axes)) != len(self.shared_axes):
            raise ValueError("Shared axes must be unique")

    def validate(self, space: SemanticSpace) -> None:
        space.validate(self.before)
        space.validate(self.after)
        space.validate(SemanticVector(dict.fromkeys(self.shared_axes, 1.0)))

    def at_depth(self, space: SemanticSpace, depth: int) -> "TemporalPattern":
        """Project a pattern together with the observations it describes."""
        if depth <= self.depth:
            return self
        hops = depth - self.depth
        return TemporalPattern(
            self.id,
            depth,
            space.project(self.before, hops),
            space.project(self.after, hops),
            self.min_distance,
            self.max_distance,
            self.weight,
            tuple(space.project(
                SemanticVector(dict.fromkeys(self.shared_axes, 1.0)), hops
            ).coordinates),
        )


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

    def __post_init__(self) -> None:
        if not self.id or self.depth < 0 or len(self.elements) < 2:
            raise ValueError("Expected an ID, nonnegative depth and at least two elements")
        if not 1 <= self.min_distance <= self.max_distance or not 0 < self.weight <= 1:
            raise ValueError("Invalid temporal distance or weight")

    def validate(self, space: SemanticSpace) -> None:
        for element in self.elements:
            space.validate(element.vector)
