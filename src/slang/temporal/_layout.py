from collections.abc import Sequence
from dataclasses import dataclass

MergeKey = tuple[int, tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Merge:
    key: MergeKey
    left: int
    right: int
    estimate: float
    score: float


def select_layout(
    size: int, candidates: Sequence[Merge],
) -> list[Merge]:
    """Optimize disjoint adjacent pairs over prefixes, then fill isolated gaps."""
    adjacent = {p.right: p for p in candidates if p.left + 1 == p.right}
    totals = [0.0] * (size + 1)
    chosen = set()
    for end in range(1, size + 1):
        totals[end] = totals[end - 1]
        pair = adjacent.get(end - 1)
        if pair and totals[pair.left] + pair.score > totals[end]:
            totals[end] = totals[pair.left] + pair.score
            chosen.add(end)
    selected = []
    end = size
    while end:
        if end in chosen:
            selected.append(adjacent[end - 1])
            end -= 2
        else:
            end -= 1
    # A nonlocal association may span unused observations. It must never
    # cross another accepted association or displace a contiguous layout.
    occupied = {i for p in selected for i in (p.left, p.right)}
    for p in sorted(candidates, key=lambda p: -p.score):
        span = range(p.left, p.right + 1)
        if occupied.isdisjoint(span):
            selected.append(p)
            occupied.update(span)
    return sorted(selected, key=lambda p: p.left)
