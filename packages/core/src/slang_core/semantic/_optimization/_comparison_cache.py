"""Reuse symmetric lexical comparisons within a set of semantic profiles."""

from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from .._vector import SemanticVector
from ._comparisons import _Matrix, compare_profiles

_Pair = tuple[str, str]
_Evidence = tuple[float, float]


def _key(a: str, b: str) -> _Pair:
    return (a, b) if a <= b else (b, a)


class _ComparisonCache:
    """One LRU per immutable semantic profile set. Never build a vocabulary square."""

    def __init__(
        self,
        profiles: Mapping[str, tuple[SemanticVector, ...]],
        weights: Mapping[str, float],
        capacity: int = 32768,
    ) -> None:
        self._profiles = profiles
        self._weights = weights
        self._capacity = capacity
        self._cache: OrderedDict[_Pair, _Evidence] = OrderedDict()

    def compare(
        self, left: Sequence[str], right: Sequence[str]
    ) -> tuple[_Matrix, _Matrix]:
        results: dict[_Pair, _Evidence] = {}
        pending: set[_Pair] = set()
        missing: dict[str, list[str]] = defaultdict(list)
        columns = tuple(dict.fromkeys(right))
        for a in dict.fromkeys(left):
            for b in columns:
                key = _key(a, b)
                if key in results or key in pending:
                    continue
                if key in self._cache:
                    self._cache.move_to_end(key)
                    results[key] = self._cache[key]
                else:
                    pending.add(key)
                    missing[a].append(b)

        # Rows with identical misses share a single dense block.
        blocks: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for a, cols in missing.items():
            blocks[tuple(cols)].append(a)
        for cols, rows in blocks.items():
            scores, details = compare_profiles(
                [self._profiles[k] for k in rows],
                [self._profiles[k] for k in cols],
                self._weights,
            )
            for i, a in enumerate(rows):
                for j, b in enumerate(cols):
                    key = _key(a, b)
                    value = float(scores[i, j]), float(details[i, j])
                    results[key] = self._cache[key] = value
                    if len(self._cache) > self._capacity:
                        self._cache.popitem(last=False)

        scores = np.empty((len(left), len(right)))
        details = np.empty_like(scores)
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                scores[i, j], details[i, j] = results[_key(a, b)]
        return scores, details
