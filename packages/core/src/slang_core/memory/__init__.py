from slang_core.possibility import Evidence, Support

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


def new_memory(heap: ConceptHeap) -> Memory:
    return IndexedMemory(heap, BranchIndex())


__all__.append("new_memory")
