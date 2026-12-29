from ._vector import SemanticVector


def combine_values(
    left: SemanticVector, right: SemanticVector, kind: str
) -> SemanticVector:
    """Saturating arithmetic on active coordinates within one interpretation."""
    sign = {"add": 1, "subtract": -1}[kind]
    result = dict(left.coordinates)
    for axis, value in right.coordinates.items():
        result[axis] = min(1.0, max(-1.0, result.get(axis, 0.0) + sign * value))
    return SemanticVector(result).sparse()
