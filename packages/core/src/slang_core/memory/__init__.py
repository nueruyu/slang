from slang_core.possibility import Evidence, ReferencePrior, Support

from ._heap import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Expected,
    NegativeValues,
    Presence,
    Values,
    members,
    pack,
)
from ._memory import Memory, Patch
from ._optimization import CachedMemory

__all__ = [
    "Calculation",
    "Expected",
    "NegativeValues",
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
    return CachedMemory(heap, reference_prior=reference_prior)


__all__.append("new_memory")
