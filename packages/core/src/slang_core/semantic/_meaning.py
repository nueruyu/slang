"""Keep roles and abstraction depths separate throughout semantic arithmetic."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import zip_longest
from types import MappingProxyType

from ._arithmetic import combine_strength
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
        return cls.project(space, fields)

    def branch(self, space: SemanticSpace, root: str) -> Meaning:
        """Restrict a connection to the requested semantic branch."""
        return Meaning(
            tuple(
                {
                    path: SemanticVector(
                        {
                            k: v
                            for k, v in vector.coordinates.items()
                            if k == root or (depth > 0 and space.has_axis(k, root))
                        }
                    )
                    for path, vector in level.items()
                }
                for depth, level in enumerate(self.levels)
            )
        )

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

    @cached_property
    def coordinates(self):
        """Keep every occurrence, ordered from the input towards its ancestors."""
        occurrences = defaultdict(list)
        for depth, level in enumerate(self.levels):
            for path, vector in level.items():
                for axis, value in vector.coordinates.items():
                    occurrences[path, axis].append((depth, value))
        return MappingProxyType({k: tuple(v) for k, v in occurrences.items()})

    def __hash__(self):
        return hash(frozenset(self.coordinates.items()))

    def negate(self, *path: str) -> Meaning:
        """Invert only the selected operand. Its type and other roles are unchanged."""
        if not self.levels or path not in self.levels[0]:
            return self
        direct = dict(self.levels[0])
        direct[path] = SemanticVector(
            {k: -x for k, x in direct[path].coordinates.items()}
        )
        return Meaning((direct, *self.levels[1:]))

    def combine(self, other: Meaning, operation: str) -> Meaning:
        if operation not in ("and", "add", "subtract"):
            raise ValueError("Unknown semantic operation")
        levels = [
            defaultdict(dict) for _ in range(max(len(self.levels), len(other.levels)))
        ]
        a, b = self.coordinates, other.coordinates
        for key in a.keys() | b.keys():
            path, axis = key
            # Pair occurrences one to one. A hop count is relative to each operand.
            for (i, x), (j, y) in zip_longest(
                a.get(key, ()), b.get(key, ()), fillvalue=(None, 0.0)
            ):
                value = combine_strength(x, y, operation)
                if value:
                    if i is None or j is None or operation == "subtract":
                        depth = i if i is not None else j
                    else:
                        depth = min(i, j)
                    levels[depth][path][axis] = value
        return Meaning(
            tuple({p: SemanticVector(v) for p, v in level.items()} for level in levels)
        )
