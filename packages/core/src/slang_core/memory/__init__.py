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
from ._optimization import BranchIndex
from ._storage import BranchStorage, Patch

__all__ = [
    "BranchIndex",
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
    return Memory(heap, BranchIndex())


__all__.append("new_memory")
