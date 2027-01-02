"""Retain alternatives without materializing their Cartesian product."""

from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class Alternatives(Generic[T]):
    """Replay a demand-driven source. Equal outcomes remain separate choices."""

    def __init__(self, source: Iterable[T]):
        self._source = iter(source)
        self._values: list[T] = []
        self.complete = False

    def __iter__(self) -> Iterator[T]:
        index = 0
        while True:
            if index < len(self._values):
                yield self._values[index]
                index += 1
            elif self.complete:
                return
            else:
                try:
                    value = next(self._source)
                except StopIteration:
                    self.complete = True
                    return
                self._values.append(value)

    @property
    def evaluated(self) -> tuple[T, ...]:
        return tuple(self._values)


def combinations(groups):
    """Visit combinations on demand; unlike itertools.product, do not pool inputs."""
    groups = tuple(Alternatives(group) for group in groups)

    def visit(index, selected):
        if index == len(groups):
            yield selected
            return
        for value in groups[index]:
            yield from visit(index + 1, (*selected, value))

    yield from visit(0, ())


def ranked_combinations(groups, *, weight):
    """Descending product order for nonnegative independent choice weights."""
    from heapq import heappop, heappush
    from math import fsum, isfinite, log

    groups = tuple(tuple(sorted(g, key=weight, reverse=True)) for g in groups)
    if any(not group for group in groups):
        return
    numeric = tuple(tuple(weight(value) for value in group) for group in groups)
    if any(not isfinite(value) or value < 0 for group in numeric for value in group):
        raise ValueError("Choice weights must be finite and nonnegative")

    def score(indices):
        values = tuple(group[i] for group, i in zip(numeric, indices, strict=True))
        return fsum(log(value) for value in values) if all(values) else float("-inf")

    initial = (0,) * len(groups)
    pending = [(-score(initial), initial)]
    seen = {initial}
    while pending:
        _, indices = heappop(pending)
        yield tuple(group[i] for group, i in zip(groups, indices, strict=True))
        for index, group in enumerate(groups):
            if indices[index] + 1 >= len(group):
                continue
            following = indices[:index] + (indices[index] + 1,) + indices[index + 1 :]
            if following not in seen:
                seen.add(following)
                heappush(pending, (-score(following), following))
