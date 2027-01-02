"""Evaluate the same semantic comparisons in the selected world's definitions."""

from slang_core.models.semantic import Comparison, TurnProjections


def world_comparisons(heap, comparisons, local):
    space = heap.space_for(local)
    if space is heap.space:
        return comparisons
    projections = TurnProjections(space)
    return tuple(
        actual
        for comparison in comparisons
        for actual in Comparison.connection(
            projections,
            comparison.left,
            comparison.right,
            ((comparison.axis, comparison.importance),),
        )
    )
