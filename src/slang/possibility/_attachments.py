"""Discrete alternatives for overlapping, indivisible groups of attachments."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from itertools import combinations

_Attachments = frozenset[tuple[int, int]]


def compatible_attachments(
    groups: tuple[_Attachments, ...], capacities: Mapping[int, int]
) -> Iterator[_Attachments]:
    """Yield maximal compatible unions, without scoring or mixing alternatives."""
    groups = tuple(dict.fromkeys(groups))

    def neighbors(edges: _Attachments) -> dict[int, set[int]]:
        result: dict[int, set[int]] = defaultdict(set)
        for source, target in edges:
            result[source].add(target)
        return result

    def fits(edges: _Attachments) -> bool:
        return all(len(row) <= capacities[pos] for pos, row in neighbors(edges).items())

    seen: set[_Attachments] = set()

    def expand(active: tuple[_Attachments, ...]) -> Iterator[_Attachments]:
        edges = frozenset().union(*active)
        if edges in seen:
            return
        seen.add(edges)
        for source, targets in sorted(neighbors(edges).items()):
            if len(targets) <= capacities[source]:
                continue
            # Split at one conflict. Removing a match removes all its attachments.
            for choice in combinations(sorted(targets), capacities[source]):
                blocked = {(source, target) for target in targets.difference(choice)}
                yield from expand(tuple(g for g in active if g.isdisjoint(blocked)))
            return
        # A later split can free a slot previously occupied by a rejected match.
        if not any(fits(edges | g) for g in groups if not g <= edges):
            yield edges

    yield from expand(groups)
