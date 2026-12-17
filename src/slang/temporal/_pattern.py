from dataclasses import dataclass

from slang.semantic import SemanticSpace, SemanticVector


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
    weight: float

    def __post_init__(self) -> None:
        if not 0 < self.weight <= 1:
            raise ValueError("Edge weight must be in (0, 1]")


@dataclass(frozen=True)
class TemporalSequence:
    """An ordered path with one directed link between successive elements."""

    id: str
    depth: int
    elements: tuple[TemporalElement, ...]
    links: tuple[TemporalLink, ...]

    def __post_init__(self) -> None:
        if not self.id or self.depth < 0 or len(self.elements) < 2:
            raise ValueError(
                "Expected an ID, nonnegative depth and at least two elements"
            )
        if len(self.links) != len(self.elements) - 1:
            raise ValueError("Expected one link per consecutive pair")

    @property
    def node_signature(self) -> tuple:
        nodes = tuple(
            (tuple(sorted(e.vector.coordinates.items())), e.importance)
            for e in self.elements
        )
        return self.depth, nodes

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


def distinct_patterns(
    patterns: tuple[TemporalSequence, ...],
) -> tuple[TemporalSequence, ...]:
    """Aliases with identical node and edge evidence share a single vote."""
    unique = {}
    for pattern in patterns:
        unique.setdefault((pattern.node_signature, pattern.links), pattern)
    return tuple(unique.values())
