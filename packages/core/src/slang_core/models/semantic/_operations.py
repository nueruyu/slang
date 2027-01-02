"""Coordinate-wise meaning operations, with independent choices per coordinate."""

from itertools import product
from operator import add, mul

from slang_core.models.common import Formula
from slang_core.models.semantic._vector import SemanticVector, coordinate_order


def _union_terms(expr, selected):
    if isinstance(expr, tuple) and expr[0] == "union" and id(expr) not in selected:
        yield from _union_terms(expr[1], selected)
        yield from _union_terms(expr[2], selected)
    else:
        yield expr


def _intersect(a, b):
    return max(min(a, b), 0) + min(max(a, b), 0)


def _operands(terms, values, selected):
    if not terms:
        yield (), selected
        return
    first, *rest = terms
    for value, branch in _scalar(first, values, selected):
        for remaining, after in _operands(rest, values, branch):
            yield (value, *remaining), after


def _scalar(expr, values, selected):
    if isinstance(expr, str):
        yield values[expr], selected
        return
    if not isinstance(expr, tuple):
        yield expr, selected
        return
    key = id(expr)
    if key in selected:
        yield selected[key], selected
        return
    if expr[0] == "union":
        operands = list(_union_terms(expr, selected))
        for row, branch in _operands(operands, values, selected):
            low, high = min(row), max(row)
            if low < 0:
                yield low, branch | {key: low}
            if high > 0 or low == high == 0:
                yield high, branch | {key: high}
    else:
        op, left, right = expr
        combine = {"intersect": _intersect, "add": add, "multiply": mul}[op]
        for (a, b), branch in _operands([left, right], values, selected):
            result = combine(a, b)
            yield result, branch | {key: result}


def evaluate(expr: Formula, **bindings: SemanticVector):
    """Broadcast scalars over the supplied coordinates. Keep equal paths distinct."""
    axes = sorted(
        {k for v in bindings.values() for k in v.coordinates}, key=coordinate_order
    )
    choices = [
        tuple(
            value
            for value, _ in _scalar(
                expr, {k: v.coordinates.get(axis, 0) for k, v in bindings.items()}, {}
            )
        )
        for axis in axes
    ]
    for row in product(*choices):
        yield SemanticVector(dict(zip(axes, row, strict=True))).sparse()
