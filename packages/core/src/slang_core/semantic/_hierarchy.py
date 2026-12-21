"""Count shared positive evidence once along each abstraction path."""

from collections.abc import Iterator, Mapping
from graphlib import TopologicalSorter
from math import sqrt


class _HierarchyWeights(Mapping[str, float]):
    def __init__(self, values: dict[str, float], parents: dict[str, set[str]]) -> None:
        self._values = values
        self._parents = parents

    def __getitem__(self, key: str) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def ancestors(self, axes: set[str]) -> set[str]:
        pending = list(axes)
        seen: set[str] = set()
        while pending:
            for parent in self._parents[pending.pop()]:
                if parent not in seen:
                    seen.add(parent)
                    pending.append(parent)
        return seen


def redundant_axes(
    a: Mapping[str, float],
    b: Mapping[str, float],
    weights: Mapping[str, float] | None,
) -> set[str]:
    """Only a shared active descendant can subsume a matching positive ancestor."""
    if not isinstance(weights, _HierarchyWeights):
        return set()
    shared = {k for k in a.keys() & b.keys() if a[k] != 0 and b[k] != 0}
    if len(shared) < 2:
        return set()
    return {k for k in shared & weights.ancestors(shared) if a[k] == b[k]}


def hierarchy_specificity(parents: Mapping[str, set[str]]) -> dict[str, float]:
    """Blend hierarchy depth with specificity based on inclusive subtree size."""
    for child, axes in parents.items():
        for axis in axes:
            if axis not in parents:
                raise ValueError(f"Unknown parent {axis} for {child}")

    # The virtual root has depth zero and is absent from the concept count.
    order = tuple(TopologicalSorter(parents).static_order())
    depth: dict[str, int] = {}
    for child in order:
        depth[child] = 1 + max((depth[p] for p in parents[child]), default=0)

    descendants: dict[str, set[str]] = {}
    weights = {}
    for child in reversed(order):
        covered = descendants.pop(child, set())
        covered.add(child)
        by_depth = 1 - 0.8 ** depth[child]
        by_share = 1 - sqrt(len(covered) / len(parents))
        weights[child] = (by_depth + by_share) / 2
        for axis in parents[child]:
            descendants.setdefault(axis, set()).update(covered)
    return weights
