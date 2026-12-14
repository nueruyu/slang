from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ._space import SemanticSpace
from ._vector import SemanticVector


@dataclass(frozen=True)
class CompositionProjection:
    """Editable left and right axis mappings for ordered vector composition."""

    left: Mapping[str, SemanticVector] = field(default_factory=dict)
    right: Mapping[str, SemanticVector] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "left", MappingProxyType(dict(self.left)))
        object.__setattr__(self, "right", MappingProxyType(dict(self.right)))

    def validate(self, space: SemanticSpace) -> None:
        for mapping in (self.left, self.right):
            space.validate(SemanticVector(dict.fromkeys(mapping, 1.0)))
            for target in mapping.values():
                space.validate(target)

    def expand_axes(self, axes: set[str]) -> set[str]:
        """Find the reachable composition axes, without scanning global axes."""
        result = set(axes)
        pending = list(axes)
        while pending:
            source = pending.pop()
            for mapping in (self.left, self.right):
                target = mapping.get(source)
                if target is None:
                    continue
                new = target.coordinates.keys() - result
                result.update(new)
                pending.extend(new)
        return result
