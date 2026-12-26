from .._memory import Memory
from ._references import ReferenceFits

__all__ = ["CachedMemory"]


class CachedMemory(Memory):
    def reference_comparison(self, dependencies, compare):
        return ReferenceFits(dependencies, compare)
