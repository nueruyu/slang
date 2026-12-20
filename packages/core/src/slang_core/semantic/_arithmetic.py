from ._vector import SemanticVector


def combine_values(
    left: SemanticVector, right: SemanticVector, kind: str
) -> SemanticVector:
    """Saturating arithmetic on active coordinates within one interpretation."""
    if kind == "and":
        a, b = left.coordinates, right.coordinates
        return SemanticVector({k: min(a[k], b[k]) for k in a.keys() & b.keys()}).sparse()
    sign = {"add": 1, "subtract": -1}[kind]
    result = dict(left.coordinates)
    for axis, value in right.coordinates.items():
        result[axis] = min(1.0, max(0.0, result.get(axis, 0.0) + sign * value))
    return SemanticVector(result).sparse()
