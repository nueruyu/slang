from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class SemanticVector:
    coordinates: Mapping[str, float]

    def __post_init__(self) -> None:
        coordinates = dict(self.coordinates)
        for axis, value in coordinates.items():
            if not axis or not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid semantic coordinate: {axis}={value}")
        object.__setattr__(self, "coordinates", MappingProxyType(coordinates))

    def sparse(self) -> "SemanticVector":
        """Canonical concept coordinates. A request may still specify a zero target."""
        if 0.0 not in self.coordinates.values():
            return self
        return SemanticVector({key: value for key, value in self.coordinates.items() if value})

    @classmethod
    def weighted_mean(cls, parts: Iterable[tuple["SemanticVector", float]]) -> "SemanticVector":
        """Each axis receives only the importance of constituents defining it."""
        totals: dict[str, float] = {}
        masses: dict[str, float] = {}
        for vector, weight in parts:
            if not isfinite(weight) or weight <= 0:
                raise ValueError("Expected positive finite importance")
            for axis, value in vector.coordinates.items():
                totals[axis] = totals.get(axis, 0.0) + value * weight
                masses[axis] = masses.get(axis, 0.0) + weight
        return cls({axis: value / masses[axis] for axis, value in totals.items()})

    def squared_errors(self, target: "SemanticVector") -> dict[str, float]:
        """Compare requested coordinates; absence incurs maximal error."""
        axes = tuple(target.coordinates)
        actual = np.array([self.coordinates.get(axis, np.nan) for axis in axes])
        expected = np.array([target.coordinates[axis] for axis in axes])
        errors = np.where(np.isnan(actual), 1.0, np.square(actual - expected))
        return dict(zip(axes, errors.tolist(), strict=True))

    def squared_differences(
        self, other: "SemanticVector", axes: Iterable[str]
    ) -> dict[str, float]:
        """Compare two vectors on explicit axes; missing values incur unit error."""
        return {
            axis: (self.coordinates[axis] - other.coordinates[axis]) ** 2
            if axis in self.coordinates and axis in other.coordinates
            else 1.0
            for axis in axes
        }

