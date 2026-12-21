from ._vector import SemanticVector


def combine_values(
    left: SemanticVector, right: SemanticVector, kind: str
) -> SemanticVector:
    """Saturating arithmetic on active coordinates within one interpretation."""
    a, b = left.coordinates, right.coordinates
    return SemanticVector(
        {
            key: combine_strength(a.get(key, 0), b.get(key, 0), kind)
            for key in a.keys() | b.keys()
        }
    ).sparse()


def combine_strength(left: float, right: float, kind: str) -> float:
    if kind == "and":
        return (
            (min(left, right) if left > 0 else max(left, right))
            if left * right > 0
            else 0.0
        )
    if kind == "add":
        return max(-1.0, min(1.0, left + right))
    if kind == "subtract":
        return combine_strength(left, -right, "add")
    raise ValueError("Unknown semantic operation")
