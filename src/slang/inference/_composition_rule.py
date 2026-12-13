from dataclasses import dataclass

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
class CompositionRule:
    id: str
    predicate: str
    slots: tuple[CompositionSlot, ...]

    def __post_init__(self) -> None:
        roles = [slot.role for slot in self.slots if slot.role is not None]
        if not self.slots or len(roles) != len(set(roles)):
            raise ValueError(f"Invalid composition slots in {self.id}")

    @property
    def roles(self) -> frozenset[str]:
        return frozenset(slot.role for slot in self.slots if slot.role is not None)
