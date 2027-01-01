from slang_core.possibility import ConceptSelectionWeights, Evidence, Support

from ._heap import ConceptHeap
from ._memory import Memory, OwnershipContext, Patch, ownership_patch
from ._optimization import CachedMemory
from ._values import (
    Address,
    Attribute,
    Calculation,
    Expected,
    Parents,
    Presence,
    Values,
    members,
    pack,
)
from ._worldline import Worldline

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
    "Worldline",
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
