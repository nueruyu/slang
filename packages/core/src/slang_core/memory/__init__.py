from slang_core.possibility import ConceptSelectionWeights, Evidence, Support

from ._heap import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Expected,
    Parents,
    Presence,
    Values,
    members,
    pack,
)
from ._memory import Memory, OwnershipContext, Patch, ownership_patch
from ._optimization import CachedMemory

__all__ = [
    "Calculation",
    "Expected",
    "Presence",
    "Parents",
    "Values",
    "members",
    "pack",
    "Evidence",
    "Support",
    "Patch",
    "Address",
    "Attribute",
    "ConceptHeap",
    "Memory",
    "ownership_patch",
    "OwnershipContext",
]


def new_memory(
    heap: ConceptHeap,
    *,
    selection_weights: ConceptSelectionWeights = ConceptSelectionWeights(),
) -> Memory:
    return CachedMemory(heap, selection_weights=selection_weights)


__all__.append("new_memory")
