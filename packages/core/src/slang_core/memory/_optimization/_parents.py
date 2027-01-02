"""Turn-local memoization of a pure parent search; never cache world facts."""

from slang_core.semantic import parent_candidates


def cached_parent_search(space, excluded):
    excluded = frozenset(excluded)
    results = {}

    def search(axes):
        key = frozenset(axes)
        if key not in results:
            results[key] = parent_candidates(space, key, exclude=excluded)
        return results[key]

    return search
