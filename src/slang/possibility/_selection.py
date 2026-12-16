from collections.abc import Hashable, Iterable
from typing import TypeVar

_T = TypeVar("_T")


def group_candidates(cells: Iterable[tuple[Hashable, _T]]) -> tuple[tuple[_T, ...], ...]:
    """Keep the order of first occurrence within and between cells."""
    groups: dict[Hashable, list[_T]] = {}
    for cell, candidate in cells:
        groups.setdefault(cell, []).append(candidate)
    return tuple(tuple(group) for group in groups.values())


def diverse_frontier(cells: Iterable[tuple[Hashable, _T]], limit: int) -> tuple[_T, ...]:
    """Take the best per cell before filling in remaining ranked alternatives."""
    seen = set()
    first, rest = [], []
    for cell, candidate in cells:
        (rest if cell in seen else first).append(candidate)
        seen.add(cell)
    return tuple((first + rest)[:limit])
