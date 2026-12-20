"""Keep roles and abstraction depths separate throughout semantic arithmetic."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ._arithmetic import combine_values
from ._composition import Composition
from ._space import SemanticSpace, TurnProjections
from ._vector import SemanticVector

Path = tuple[str, ...]
_EMPTY = SemanticVector({})


@dataclass(frozen=True)
class Meaning:
    """Sparse unweighted coordinates indexed by role path and depth."""

    levels: tuple[Mapping[Path, SemanticVector], ...]

    def __post_init__(self):
        levels = [
            MappingProxyType({k: v for k, v in level.items() if v.coordinates})
            for level in self.levels
        ]
        while levels and not levels[-1]:
            levels.pop()
        object.__setattr__(self, "levels", tuple(levels))

    @classmethod
    def project(cls, space: SemanticSpace, fields: Mapping[Path, SemanticVector]):
        levels = []
        for path, vector in fields.items():
            for depth, value in enumerate(space.abstraction_levels(vector)):
                if len(levels) == depth:
                    levels.append({})
                levels[depth][path] = value
        return cls(tuple(levels))

    @classmethod
    def from_term(cls, space: SemanticSpace, term: str | Composition):
        """Keep inherited properties and local edits off the label axis."""
        if isinstance(term, str):
            term = Composition({term})
        fields = {(): term.vector(space.concepts)}
        projections = TurnProjections(space)
        axes = {axis for name in term.labels for axis, _ in space.properties(name)}
        axes.update(edit.attribute for edit in term.changes)
        for axis in axes:
            fields["attribute", axis] = projections.attribute(term, axis)
        for edit in term.changes:
            if edit.kind == "remove":
                path = ("remove", edit.attribute)
                fields[path] = combine_values(
                    fields.get(path, _EMPTY), space.project_concept(edit.value), "add"
                )
        return cls.project(space, fields)

    def under(self, *prefix: str) -> Meaning:
        return Meaning(
            tuple(
                {prefix + path: v for path, v in level.items()} for level in self.levels
            )
        )

    def at(self, depth: int, *path: str) -> SemanticVector:
        if depth < 0:
            raise ValueError("Expected nonnegative depth")
        if depth >= len(self.levels):
            return _EMPTY
        return self.levels[depth].get(path, _EMPTY)

    def combine(self, other: Meaning, operation: str) -> Meaning:
        if operation not in ("and", "add", "subtract"):
            raise ValueError("Unknown semantic operation")
        levels = []
        for depth in range(max(len(self.levels), len(other.levels))):
            left = self.levels[depth] if depth < len(self.levels) else {}
            right = other.levels[depth] if depth < len(other.levels) else {}
            levels.append(
                {
                    path: combine_values(
                        left.get(path, _EMPTY), right.get(path, _EMPTY), operation
                    )
                    for path in left.keys() | right.keys()
                }
            )
        return Meaning(tuple(levels))
