from slang_core.possibility import Evidence, Support

from ._heap import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Confidence,
    Expected,
    Presence,
    Removals,
    SupportLevels,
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
    "Confidence",
    "SupportLevels",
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
