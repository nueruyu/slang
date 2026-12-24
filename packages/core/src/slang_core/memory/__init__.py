from slang_core.possibility import Evidence, ReferencePrior, Support

from ._heap import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Expected,
    Presence,
    Removals,
    Values,
    members,
    pack,
)
from ._memory import Memory
from ._optimization import BranchIndex, IndexedMemory
from ._storage import BranchList, BranchStorage, Patch

__all__ = [
    "BranchIndex",
    "BranchList",
    "BranchStorage",
    "Calculation",
    "Expected",
    "Removals",
    "Presence",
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
]


def new_memory(
    heap: ConceptHeap, *, reference_prior: ReferencePrior = ReferencePrior()
) -> Memory:
    return IndexedMemory(heap, BranchIndex(), reference_prior=reference_prior)


__all__.append("new_memory")
