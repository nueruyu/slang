from dataclasses import dataclass
from math import isfinite

from slang.semantics import SemanticVector


@dataclass(frozen=True)
class CompositionSlot:
    target: SemanticVector
    role: str | None = None
    canonical_concept: str | None = None

    def __post_init__(self) -> None:
        if (self.role is None) == (self.canonical_concept is None):
            raise ValueError("A slot must bind a role or name a canonical concept")
        if not self.target.coordinates:
            raise ValueError("A slot must define at least one target coordinate")


@dataclass(frozen=True)
class CompositionRelation:
    """A preference for similar coordinates between two bound roles."""

    left_role: str
    right_role: str
    axes: tuple[str, ...]
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.left_role or not self.right_role or self.left_role == self.right_role:
            raise ValueError("A composition relation requires distinct roles")
        if not self.axes or len(set(self.axes)) != len(self.axes):
            raise ValueError("Relation axes must be nonempty and unique")
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Relation weight must be finite and positive")


@dataclass(frozen=True)
class CompositionRule:
    id: str
    predicate: str
    slots: tuple[CompositionSlot, ...]
    relations: tuple[CompositionRelation, ...] = ()

    def __post_init__(self) -> None:
        roles = [slot.role for slot in self.slots if slot.role is not None]
        if not self.slots or len(roles) != len(set(roles)):
            raise ValueError(f"Invalid composition slots in {self.id}")
        if any(
            relation.left_role not in roles or relation.right_role not in roles
            for relation in self.relations
        ):
            raise ValueError(f"Unknown relation role in {self.id}")

    @property
    def roles(self) -> frozenset[str]:
        return frozenset(slot.role for slot in self.slots if slot.role is not None)
