"""Memoize parent queries without changing the parent selection rule."""

from slang_core.inference._parents import ParentSearch


class CachedParentSearch(ParentSearch):
    def __init__(self, space, excluded=()):
        super().__init__(space, excluded)
        self.results = {}

    def find(self, axes):
        key = frozenset(axes)
        if key not in self.results:
            self.results[key] = super().find(key)
        return self.results[key]
