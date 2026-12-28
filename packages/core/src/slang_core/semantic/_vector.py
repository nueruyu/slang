from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

Coordinate = str | int | tuple[str, str]


def coordinate_order(axis: Coordinate):
    """Keep a deterministic order within and across coordinate kinds."""
    return type(axis).__name__, axis


@dataclass(frozen=True)
class SemanticVector:
    coordinates: Mapping[Coordinate, float]

    def __post_init__(self) -> None:
        coordinates = dict(self.coordinates)
        for axis, value in coordinates.items():
            if (
                (not axis and type(axis) is not int)
                or not isfinite(value)
                or not -1.0 <= value <= 1.0
            ):
                raise ValueError(f"Invalid semantic coordinate: {axis}={value}")
        object.__setattr__(self, "coordinates", MappingProxyType(coordinates))

    def sparse(self) -> "SemanticVector":
        """Canonical concept coordinates. A request may still specify a zero target."""
        if 0.0 not in self.coordinates.values():
            return self
        return SemanticVector(
            {key: value for key, value in self.coordinates.items() if value}
        )


def pooled(components):
    """Repeated paths count once per direction. Opposite components cancel."""
    bounds = {}
    for key, value in components:
        low, high = bounds.get(key, (0.0, 0.0))
        bounds[key] = min(low, value), max(high, value)
    return {key: low + high for key, (low, high) in bounds.items() if low + high}
