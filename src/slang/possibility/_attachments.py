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
    coupled = {s for group in groups if len(group) > 1 for s, _ in group}
    independent: dict[int, set[int]] = defaultdict(set)
    remaining = []
    for group in groups:
        if len(group) == 1:
            ((source, target),) = group
            if source not in coupled:
                independent[source].add(target)
                continue
        remaining.append(group)

    # A source touched only by singleton matches cannot constrain other rows.
    # Keep their choices factored until the caller requests a concrete graph.
    fixed = set()
    rows = []
    for source, targets in sorted(independent.items()):
        if len(targets) <= capacities[source]:
            fixed.update((source, target) for target in targets)
        else:
            rows.append((source, sorted(targets)))

    def attach(index: int, edges: _Attachments) -> Iterator[_Attachments]:
        if index == len(rows):
            yield edges
            return
        source, targets = rows[index]
        for choice in combinations(targets, capacities[source]):
            yield from attach(index + 1, edges.union((source, t) for t in choice))

    for edges in _coupled_unions(tuple(remaining), capacities):
        yield from attach(0, edges.union(fixed))


def _coupled_unions(
    groups: tuple[_Attachments, ...], capacities: Mapping[int, int]
) -> Iterator[_Attachments]:
    """Keep every match whole when sources share structural constraints."""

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
