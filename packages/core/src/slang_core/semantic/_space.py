from collections.abc import Sequence
from functools import cached_property
from types import MappingProxyType

from ._affinity import SparseComparison, VectorComparison
from ._composition import Composition
from ._concept import Concept
from ._hierarchy import _HierarchyWeights, hierarchy_specificity
from ._vector import SemanticVector


class _Levels:
    """Grow a concept projection and its axis index together."""

    def __init__(self, vector: SemanticVector):
        self.vectors: list[SemanticVector] = []
        self.axes: dict[str, list[tuple[int, float]]] = {}
        self.finished = False
        self.append(vector)

    def append(self, vector: SemanticVector) -> None:
        depth = len(self.vectors)
        self.vectors.append(vector)
        for axis, value in vector.coordinates.items():
            self.axes.setdefault(axis, []).append((depth, value))
        self.finished = not vector.coordinates


class SemanticSpace:
    def __init__(
        self, concepts: Sequence[Concept], *, comparison: VectorComparison | None = None
    ) -> None:
        self.comparison = comparison or SparseComparison()
        by_id = {concept.id: concept for concept in concepts}
        if len(by_id) != len(concepts) or any(not key for key in by_id):
            raise ValueError("Concept identifiers must be nonempty and unique")
        self.concepts = MappingProxyType(by_id)
        for concept in concepts:
            refs = set(concept.labels)
            for axis, values in concept.attributes.items():
                refs.add(axis)
                refs.update(values)
            if missing := refs - by_id.keys():
                raise ValueError(f"Unknown concept references: {sorted(missing)}")
        self._validate_abstraction_graph()
        self._levels: dict[str, _Levels] = {}
        self._properties: dict[str, tuple[tuple[str, str], ...]] = {}

    def properties(self, key: str) -> tuple[tuple[str, str], ...]:
        """Union the vocabulary attributes reachable through labels."""
        if key not in self._properties:
            pairs = set()
            pending = [key]
            seen = set()
            while pending:
                current = pending.pop()
                if current in seen:
                    continue
                seen.add(current)
                concept = self.concepts[current]
                pairs.update(
                    (axis, value)
                    for axis, values in concept.attributes.items()
                    for value in values
                )
                pending.extend(concept.labels)
            self._properties[key] = tuple(sorted(pairs))
        return self._properties[key]

    @cached_property
    def weights(self) -> _HierarchyWeights:
        parents = {name: set(concept.labels) for name, concept in self.concepts.items()}
        automatic = hierarchy_specificity(parents)
        return _HierarchyWeights(
            {
                name: axis.specificity
                if axis.specificity is not None
                else automatic[name]
                for name, axis in self.concepts.items()
            },
            parents,
        )

    def _expand(self, key: str, until: str | None = None) -> _Levels:
        if key not in self._levels:
            self._levels[key] = _Levels(self.concepts[key].vector)
        return self._extend(self._levels[key], until)

    def _extend(self, levels: _Levels, until: str | None = None) -> _Levels:
        while not levels.finished and until not in levels.axes:
            projected = self._project_once(levels.vectors[-1], retain_terminal=False)
            if not projected.coordinates:
                levels.finished = True
                break
            levels.append(projected)
        return levels

    def has_axis(self, key: str, axis: str) -> bool:
        """Presence can stop at its first witness."""
        return axis in self._expand(key, until=axis).axes

    def observations(self, key: str, axis: str) -> tuple[tuple[int, float], ...]:
        """Scoring needs every observation, even after a successful presence check."""
        return tuple(self._expand(key).axes.get(axis, ()))

    def concept_levels(self, key: str) -> tuple[SemanticVector, ...]:
        return tuple(self._expand(key).vectors)

    def validate(self, vector: SemanticVector) -> None:
        unknown = {axis for axis in vector.coordinates if axis not in self.concepts}
        if unknown:
            raise ValueError(f"Unknown concept references: {sorted(unknown)}")

    def abstract(self, vector: SemanticVector) -> SemanticVector:
        """Average defined coordinates using positive parent associations."""
        self.validate(vector)
        return self._project_once(vector, retain_terminal=False)

    def _project_once(
        self, vector: SemanticVector, *, retain_terminal: bool
    ) -> SemanticVector:
        totals: dict[str, float] = {}
        masses: dict[str, float] = {}
        for axis, value in vector.coordinates.items():
            links = self.concepts[axis].vector.coordinates
            if retain_terminal and not any(links.values()):
                links = {axis: 1.0}
            for parent, weight in links.items():
                if weight > 0:
                    totals[parent] = (
                        totals.get(parent, 0.0)
                        + (value if parent == axis else abs(value)) * weight
                    )
                    masses[parent] = masses.get(parent, 0.0) + weight
        return SemanticVector({k: total / masses[k] for k, total in totals.items()})

    def project_concept(self, concept_id: str, depth: int = 0) -> SemanticVector:
        """Start at the concept itself and follow its properties one hop per level."""
        return self.project(SemanticVector({concept_id: 1.0}), depth)

    def project(self, vector: SemanticVector, depth: int) -> SemanticVector:
        """Project repeatedly, retaining terminal axes at every resolution."""
        if depth < 0:
            raise ValueError("Projection depth must be nonnegative")
        self.validate(vector)
        for _ in range(depth):
            projected = self._project_once(vector, retain_terminal=True)
            if projected == vector:
                break
            vector = projected
        return vector

    def abstraction_levels(self, vector: SemanticVector) -> tuple[SemanticVector, ...]:
        self.validate(vector)
        levels = [vector]
        while levels[-1].coordinates:
            next_level = self.abstract(levels[-1])
            if not next_level.coordinates:
                break
            levels.append(next_level)
        return tuple(levels)

    def _validate_abstraction_graph(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(axis_id: str) -> None:
            if axis_id in visiting:
                raise ValueError(f"Cyclic semantic abstraction at {axis_id}")
            if axis_id in visited:
                return
            visiting.add(axis_id)
            for parent in self.concepts[axis_id].labels:
                visit(parent)
            visiting.remove(axis_id)
            visited.add(axis_id)

        for axis_id in self.concepts:
            visit(axis_id)


class TurnProjections:
    """Share projected coordinates across expressions without sharing their identity."""

    def __init__(self, space: SemanticSpace):
        self.space = space
        self._terms: dict[Composition, _Levels] = {}
        self._vectors: dict[tuple[tuple[str, float], ...], _Levels] = {}

    def _levels(self, term: Composition) -> _Levels:
        if term not in self._terms:
            vector = term.vector(self.space.concepts)
            signature = tuple(vector.coordinates.items())
            if signature not in self._vectors:
                self._vectors[signature] = _Levels(vector)
            self._terms[term] = self._vectors[signature]
        return self._terms[term]

    def comparison_vector(self, term: str | Composition) -> SemanticVector:
        """Align a modified concept with its base at the same resolution."""
        if isinstance(term, Composition) and len(term.labels) == 1:
            term = next(iter(term.labels))
        return self.vector(term)

    def attribute(self, term: str | Composition, axis: str) -> SemanticVector:
        """Project value identities separately from the subject's labels."""
        names = (term,) if isinstance(term, str) else term.labels
        values = {
            v for key in names for a, v in self.space.properties(key) if a == axis
        }
        signed = dict.fromkeys(sorted(values), 1.0)
        if isinstance(term, Composition):
            for edit in term.changes:
                if edit.attribute == axis:
                    if edit.kind == "include":
                        signed[edit.value] = 1.0
                    elif edit.kind == "remove":
                        signed[edit.value] = -1.0
        return SemanticVector(signed)

    def vector(self, term: str | Composition) -> SemanticVector:
        if isinstance(term, str):
            return self.space.concepts[term].vector
        return self._levels(term).vectors[0]

    def observations(
        self, term: str | Composition, axis: str
    ) -> tuple[tuple[int, float], ...]:
        if isinstance(term, str):
            return self.space.observations(term, axis)
        levels = self.space._extend(self._levels(term))
        return tuple(levels.axes.get(axis, ()))
