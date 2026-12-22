"""Count shared positive evidence once along each abstraction path."""

from collections.abc import Iterator, Mapping

from ._vector import Coordinate


class _HierarchyWeights(Mapping[Coordinate, float]):
    def __init__(
        self, values: dict[Coordinate, float], parents: dict[str, set[str]]
    ) -> None:
        self._values = values
        self._parents = parents

    def __getitem__(self, key: Coordinate) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[Coordinate]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def ancestors(self, axes: set[Coordinate]) -> set[str]:
        pending = list(axes)
        seen: set[str] = set()
        while pending:
            for parent in self._parents.get(pending.pop(), ()):
                if parent not in seen:
                    seen.add(parent)
                    pending.append(parent)
        return seen


def redundant_axes(
    a: Mapping[Coordinate, float],
    b: Mapping[Coordinate, float],
    weights: Mapping[Coordinate, float] | None,
) -> set[Coordinate]:
    """Only a shared active descendant can subsume a matching positive ancestor."""
    if not isinstance(weights, _HierarchyWeights):
        return set()
    shared = {k for k in a.keys() & b.keys() if a[k] > 0 and b[k] > 0}
    if len(shared) < 2:
        return set()
    return {k for k in shared & weights.ancestors(shared) if a[k] == b[k]}
