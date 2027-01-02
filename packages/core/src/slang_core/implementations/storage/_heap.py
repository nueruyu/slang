"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections.abc import Iterable, Iterator, Mapping
from copy import copy

from slang_core.implementations.storage._addresses import ConceptAddresses
from slang_core.implementations.storage._definitions import ConceptDefinitions
from slang_core.models.memory._values import (
    Address,
    Attribute,
    Axis,
    Calculation,
    Expected,
    Parents,
    Presence,
    Values,
    _vector,
    members,
    pack,
)
from slang_core.models.semantic import Composition, Concept, SemanticVector


class ConceptHeap:
    def __init__(self, vocabulary: Mapping[str, Concept]):
        self.definitions = ConceptDefinitions(vocabulary)
        self._meanings: dict[str, SemanticVector] = {}
        self._addresses = ConceptAddresses()

    @property
    def space(self):
        return self.definitions.space

    @property
    def introduced(self):
        return self.definitions.introduced

    @property
    def conditional(self):
        return self._addresses.conditional

    @property
    def temporary_active(self):
        return self._addresses.temporary_ids is not None

    def snapshot(self):
        """Detach addresses and definitions so returned results survive collection."""
        result = copy(self)
        result.definitions = self.definitions.snapshot()
        result._addresses = self._addresses.snapshot()
        result._meanings = self._meanings.copy()
        return result

    def uses(self, concepts: Mapping[str, Concept]) -> bool:
        return self.definitions.uses(concepts)

    def introduce(self, identifiers: Iterable[str]) -> None:
        self.definitions.introduce(identifiers)

    def space_for(self, local=None):
        return self.definitions.view(
            {
                name: members(
                    (local or {}).get((name, Parents()), self.local(name, Parents()))
                )
                for name in self.introduced
            }
        )

    def observations(self, subject, local=None):
        """Explicit fields only; inferred parents must not become new evidence."""
        fields = dict(self._addresses.edges.get(subject, {}))
        fields.update({a: v for (s, a), v in (local or {}).items() if s == subject})
        return {
            a: _vector(v).coordinates
            for a, v in fields.items()
            if isinstance(a, (str, int)) and v is not None
        }

    def meaning(self, address: Address, overrides=None) -> SemanticVector:
        space = self.space_for(overrides)
        if space is not self.space:
            if isinstance(address, str):
                return space.concepts[address].meaning(space.concepts)
            if address in self._addresses.origins:
                return (
                    self._addresses.origins[address]
                    .materialize(address)
                    .meaning(space.concepts)
                )
        if isinstance(address, str):
            if address not in self._meanings:
                self._meanings[address] = self.definitions.concepts[address].meaning(
                    self.definitions.concepts
                )
            return self._meanings[address]
        return self._addresses.dynamic[address]

    def labels(self, subject: Address) -> frozenset[str]:
        if isinstance(subject, str):
            return self.definitions.concepts[subject].labels
        if subject in self._addresses.origins:
            return self._addresses.origins[subject].labels
        return frozenset()

    def local(self, subject: Address, attribute: Axis) -> Values:
        return self._addresses.edges.get(subject, {}).get(attribute)

    def facts(self):
        """Freeze the published prefix for later evaluation of an input."""
        return frozenset(
            ((subject, axis), value)
            for subject, fields in self._addresses.edges.items()
            if not self.is_temporary(subject)
            for axis, value in fields.items()
        )

    def with_facts(self, facts):
        """Read-only evaluation view with an earlier prefix and shared addresses."""
        view = copy(self)
        view._addresses = copy(self._addresses)
        view._addresses.edges = {}
        for (subject, axis), value in facts:
            view._addresses.edges.setdefault(subject, {})[axis] = value
        return view

    def _definition(self, subject, concepts=None):
        if isinstance(subject, str):
            return (concepts or self.definitions.concepts)[subject]
        origin = self._addresses.origins.get(subject)
        return (
            Concept(subject, origin.labels) if origin is not None else Concept(subject)
        )

    def resolved_attributes(self, subject, overrides=None):
        concepts = self.space_for(overrides).concepts
        concept = self._definition(subject, concepts)
        sources = (
            concept.identities(concepts) if isinstance(subject, str) else {subject}
        )
        edits = {}
        for source in sources:
            fields = dict(self._addresses.edges.get(source, {}))
            fields.update(
                {
                    axis: value
                    for (s, axis), value in (overrides or {}).items()
                    if s == source
                }
            )
            edits[source] = {
                axis: _vector(value).coordinates
                for axis, value in fields.items()
                if isinstance(axis, (str, int)) and value is not None
            }
        return concept.resolved_attributes(concepts, edits)

    def declares(self, subject, axis):
        return axis in self._definition(subject).resolved_attributes(
            self.definitions.concepts
        )

    def has_attribute(self, subject, attribute, overrides=None):
        if isinstance(attribute, (Presence, Parents)):
            return self.field(subject, attribute, overrides).coordinates != {}
        return attribute in self.resolved_attributes(subject, overrides)

    def stored_subjects(self) -> set[Address]:
        """Addresses with published facts, excluding calculated vectors."""
        return {
            s
            for s in self._addresses.edges
            if isinstance(s, str) or s in self._addresses.origins
        }

    def references(self, subject: Address) -> Iterator[Address]:
        """Follow stored and declared links when finding snapshot dependencies."""
        for values in self._addresses.edges.get(subject, {}).values():
            yield from members(values)
        if isinstance(subject, str):
            definition = self.definitions.concepts[subject]
            for values in definition.attributes.values():
                yield from values
        elif (
            subject not in self._addresses.origins
            and subject in self._addresses.dynamic
        ):
            for coordinate in self._addresses.dynamic[subject].coordinates:
                if isinstance(coordinate, tuple):
                    yield coordinate[1]

    def observed_axes(self, subject: Address, local: Mapping[Attribute, Values]):
        """Owned fields, without resolving or calculating their values."""
        sources = {subject}
        if isinstance(subject, str):
            sources.update(
                self.definitions.concepts[subject].identities(self.definitions.concepts)
            )
        axes = {k for s in sources for k in self._addresses.edges.get(s, ())}
        axes.update(k for (s, k), v in local.items() if s in sources and v is not None)
        return frozenset(axis for axis in axes if isinstance(axis, str))

    def observed_attributes(self, subject: Address, local: Mapping[Attribute, Values]):
        """Current overrides of the construction, including cleared fields."""
        return {
            axis: dict(self.field(subject, axis, local).coordinates)
            for axis in self.observed_axes(subject, local)
        }

    def field(self, subject, attribute, overrides=None) -> SemanticVector:
        if isinstance(attribute, (Presence, Parents)):
            key = subject, attribute
            return _vector((overrides or {}).get(key, self.local(*key)))
        return self.resolved_attributes(subject, overrides).field(attribute)

    def read(self, subject, attribute, overrides=None) -> Values:
        field = self.field(subject, attribute, overrides)
        return pack(
            SemanticVector({k: v for k, v in field.coordinates.items() if v > 0})
        )

    def is_temporary(self, address: Address) -> bool:
        return (
            self._addresses.temporary_ids is not None
            and address in self._addresses.temporary_ids
        )

    def has_facts(
        self, address: Address, local: Mapping[Attribute, Values] | None = None
    ) -> bool:
        """Negative coordinates are evidence too. Absent overrides mask stored facts."""
        if not local:
            return bool(self._addresses.edges.get(address))
        return any(
            s == address and v is not None for (s, _), v in local.items()
        ) or any(
            (address, axis) not in local
            for axis in self._addresses.edges.get(address, ())
        )

    def allocate(
        self, meaning: SemanticVector, *, calculation: Calculation | None = None
    ) -> int:
        if calculation is not None and calculation.operand is not None:
            self.meaning(calculation.operand)
        return self._addresses.allocate(meaning, calculation)

    def compose(self, expression: Composition) -> Address:
        """Intern exact construction values locally. The index is not a GC root."""
        known = self.lookup(expression)
        if known is not None:
            return known
        return self.create(expression)

    def create(self, expression: Composition) -> int:
        """Allocate a distinct subject even for an already known description."""
        concept = expression.materialize(self._addresses.next)
        address = self.allocate(concept.meaning(self.definitions.concepts))
        self._addresses.origins[address] = expression
        self._addresses.by_origin.setdefault(expression, {})[address] = None
        for label in expression.labels:
            self._addresses.instances.setdefault(label, {})[address] = None
        return address

    def lookup(self, expression: Composition) -> int | None:
        return next(iter(self._addresses.by_origin.get(expression, ())), None)

    def origin(self, address: Address) -> Composition:
        return (
            Composition(frozenset({address}))
            if isinstance(address, str)
            else self._addresses.origins[address]
        )

    def instances(self, label: str) -> tuple[int, ...]:
        return tuple(self._addresses.instances.get(label, {}))

    def derive(self, meaning: SemanticVector, edges: Mapping[Address, Address]) -> int:
        for key, value in edges.items():
            self.meaning(key)
            self.meaning(value)
        address = self.allocate(meaning)
        self._addresses.edges[address] = dict(edges)
        return address

    def materialize(self, value: Address | Composition) -> Address:
        return self.compose(value) if isinstance(value, Composition) else value

    def matches(self, actual: Values, expected: Expected) -> bool:
        if isinstance(expected, Calculation):
            return any(
                self._addresses.calculations.get(v) == expected for v in members(actual)
            )
        if isinstance(expected, tuple):
            coords = _vector(actual).coordinates
            return any(
                (
                    all(coords.get(k, 0) == v for k, v in row.coordinates.items())
                    if row.coordinates
                    else not coords
                )
                for row in expected
            )
        return not members(actual) if expected is None else expected in members(actual)

    def matches_all(
        self,
        conditions: Iterable[tuple[Attribute, Expected]],
        local: Mapping[Attribute, Values],
    ) -> bool:
        return all(
            self.matches(
                pack(self.field(*key, local))
                if isinstance(expected, tuple)
                else self.read(*key, local),
                expected,
            )
            for key, expected in conditions
        )

    def temporary(self):
        return self._addresses.temporary()

    def commit(self, changes, roots=(), *, subjects=None):
        """Validate all referenced meanings before changing published storage."""
        roots = tuple(roots)
        for root in roots:
            self.meaning(root)
        for (subject, axis), value in changes.items():
            self.meaning(subject)
            if isinstance(axis, (str, int)):
                self.meaning(axis)
            for address in members(value):
                self.meaning(address)
        self._addresses.commit(changes, roots, subjects=subjects)
