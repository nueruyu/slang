"""Immutable slot expressions. A slot selects addresses or their meanings."""

from math import isfinite

Formula = str | int | float | tuple[str, "Formula", "Formula"]

UNION = ("union", "current", "input")
NEGATED = ("union", "current", ("multiply", "input", -1))


def formula(raw) -> Formula:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        op, left, right = raw
        if op in ("union", "intersect", "multiply", "add"):
            if op == "union" and right == "current":
                left, right = right, left
            return op, formula(left), formula(right)
    if type(raw) in (float, int) and isfinite(raw):
        return raw
    if raw in ("current", "input", "left", "right"):
        return raw
    raise ValueError(f"Invalid semantic expression: {raw!r}")


def variables(expr: Formula) -> set[str]:
    if isinstance(expr, tuple):
        return variables(expr[1]) | variables(expr[2])
    return {expr} if isinstance(expr, str) else set()


def substitute(expr: Formula, **values: Formula) -> Formula:
    """Replace variables without changing evaluation order."""
    if not isinstance(expr, tuple):
        return values.get(expr, expr)
    op, a, b = expr
    return op, substitute(a, **values), substitute(b, **values)
