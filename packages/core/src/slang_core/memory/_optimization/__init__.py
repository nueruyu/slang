from .._memory import Memory
from ._parents import cached_parent_search
from ._references import ReferenceFits

__all__ = ["CachedMemory"]


class CachedMemory(Memory):
    def parent_search(self):
        return cached_parent_search(self.heap.space, self.heap.introduced)

    def reference_comparison(self, dependencies, compare):
        return ReferenceFits(dependencies, compare)
