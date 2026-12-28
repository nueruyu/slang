"""Coordinate-wise meaning operations, with independent choices per coordinate."""

from itertools import product
from operator import add, mul

from slang_core.common import Formula

from ._vector import SemanticVector, coordinate_order


def _union_terms(expr):
    if isinstance(expr, tuple) and expr[0] == "union":
        yield from _union_terms(expr[1])
        yield from _union_terms(expr[2])
    else:
        yield expr


def _intersect(a, b):
    return max(min(a, b), 0) + min(max(a, b), 0)


def _scalar(expr, values):
    if isinstance(expr, str):
        yield values[expr]
    elif not isinstance(expr, tuple):
        yield expr
    elif expr[0] == "union":
        # Each sign sees only its own side of zero in this UNION tree.
        # Do not flatten through another operator or across existing worlds.
        for row in product(*(_scalar(term, values) for term in _union_terms(expr))):
            low, high = min(row), max(row)
            if low < 0:
                yield low
            if high > 0 or low == high == 0:
                yield high
    else:
        op, left, right = expr
        combine = {"intersect": _intersect, "add": add, "multiply": mul}[op]
        for a, b in product(_scalar(left, values), _scalar(right, values)):
            yield combine(a, b)


def evaluate(expr: Formula, **bindings: SemanticVector):
    """Broadcast scalars over the supplied coordinates. Keep equal paths distinct."""
    axes = sorted(
        {k for v in bindings.values() for k in v.coordinates}, key=coordinate_order
    )
    choices = [
        tuple(
            _scalar(expr, {k: v.coordinates.get(axis, 0) for k, v in bindings.items()})
        )
        for axis in axes
    ]
    for row in product(*choices):
        yield SemanticVector(dict(zip(axes, row, strict=True))).sparse()


def evaluate_field(expr: Formula, **bindings: SemanticVector):
    """Signed references store no magnitudes. Never silently truncate one."""
    for result in evaluate(expr, **bindings):
        if any(abs(v) != 1 for v in result.coordinates.values()):
            raise ValueError("Use left/right for numerical meaning arithmetic")
        yield result
