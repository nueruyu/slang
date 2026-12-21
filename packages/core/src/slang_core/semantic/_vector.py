from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class SemanticVector:
    coordinates: Mapping[str | int | tuple[str, str], float]

    def __post_init__(self) -> None:
        coordinates = dict(self.coordinates)
        for axis, value in coordinates.items():
            if (
                (not axis and type(axis) is not int)
                or not isfinite(value)
                or not 0.0 <= value <= 1.0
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

    def squared_errors(self, target: "SemanticVector") -> dict[str, float]:
        """Compare requested coordinates; absence incurs maximal error."""
        axes = tuple(target.coordinates)
        actual = np.array([self.coordinates.get(axis, np.nan) for axis in axes])
        expected = np.array([target.coordinates[axis] for axis in axes])
        errors = np.where(np.isnan(actual), 1.0, np.square(actual - expected))
        return dict(zip(axes, errors.tolist(), strict=True))
