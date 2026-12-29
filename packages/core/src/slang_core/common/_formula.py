"""Immutable slot expressions. A slot selects addresses or their meanings."""

from math import isfinite

Formula = str | int | float | tuple[str, "Formula", "Formula"]

UNION = ("union", "current", "input")
NEGATED = ("union", "current", ("multiply", "input", -1))


def formula(raw) -> Formula:
    cache = {}

    def parse(value):
        if isinstance(value, (list, tuple)) and len(value) == 3:
            key = id(value)
            if key in cache:
                return cache[key]
            op, left, right = value
            if op in ("union", "intersect", "multiply", "add"):
                if op == "union" and right == "current":
                    left, right = right, left
                cache[key] = op, parse(left), parse(right)
                return cache[key]
        if type(value) in (float, int) and isfinite(value):
            return value
        if value in ("current", "input", "left", "right"):
            return value
        raise ValueError(f"Invalid semantic expression: {value!r}")

    return parse(raw)


def variables(expr: Formula) -> set[str]:
    if isinstance(expr, tuple):
        return variables(expr[1]) | variables(expr[2])
    return {expr} if isinstance(expr, str) else set()


def substitute(expr: Formula, **values: Formula) -> Formula:
    """Replace variables without changing evaluation order."""
    cache = {}

    def replace(node):
        if not isinstance(node, tuple):
            return values.get(node, node)
        key = id(node)
        if key not in cache:
            op, a, b = node
            cache[key] = op, replace(a), replace(b)
        return cache[key]

    return replace(expr)
