from collections.abc import Mapping

from ._hierarchy import redundant_axes
from ._vector import SemanticVector


def vector_information(
    vector: SemanticVector, weights: Mapping[str, float] | None
) -> float:
    """Expected specificity of a positive property, weighted by its activation."""
    if weights is None:
        return 1.0
    axes = vector.coordinates
    retained = sorted(axes.keys() - redundant_axes(axes, axes, weights))
    mass = sum(axes[a] for a in retained)
    return sum(weights[a] * axes[a] for a in retained) / mass if mass else 0.0
