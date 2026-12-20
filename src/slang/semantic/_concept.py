from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

from ._vector import SemanticVector


@dataclass(frozen=True)
class Concept:
    """A named set of labels and direct, axis-qualified references."""

    id: str
    labels: frozenset[str] = frozenset()
    description: str = ""
    specificity: float | None = None
    attributes: Mapping[str, frozenset[str]] = field(default_factory=dict, hash=False)
    _weights: tuple[tuple[str, float], ...] = field(init=False, default=(), repr=False)

    def __post_init__(self) -> None:
        labels = self.labels
        # Preserve fractional inputs from the numerical experiments and legacy files.
        if isinstance(labels, SemanticVector):
            coordinates = labels.sparse().coordinates
            object.__setattr__(
                self,
                "_weights",
                tuple(sorted((k, v) for k, v in coordinates.items() if v != 1)),
            )
            labels = coordinates.keys()
        if isinstance(labels, str):
            raise ValueError("Expected a set of labels")
        object.__setattr__(self, "labels", frozenset(labels))
        if any(isinstance(v, str) for v in self.attributes.values()):
            raise ValueError("Expected a set of attribute values")
        object.__setattr__(
            self,
            "attributes",
            MappingProxyType({k: frozenset(v) for k, v in self.attributes.items()}),
        )
        if self.specificity is not None and not 0 <= self.specificity <= 1:
            raise ValueError("Specificity must be in [0, 1]")

    @cached_property
    def vector(self) -> SemanticVector:
        return SemanticVector(
            dict.fromkeys(sorted(self.labels), 1.0) | dict(self._weights)
        )
