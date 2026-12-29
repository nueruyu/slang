"""Evaluate the same semantic comparisons in the selected world's definitions."""

from slang_core.scoring import Comparison
from slang_core.semantic import TurnProjections


def world_comparisons(heap, comparisons, local):
    space = heap.space_for(local)
    if space is heap.space:
        return comparisons
    projections = TurnProjections(space)
    return tuple(
        actual
        for comparison in comparisons
        if (
            actual := Comparison.compare(
                projections,
                comparison.left,
                comparison.right,
                comparison.axis,
                comparison.importance,
            )
        )
        is not None
    )
