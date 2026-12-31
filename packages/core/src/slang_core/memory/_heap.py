"""One address space per dialogue. Static vocabulary is shared read-only."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TypeAlias

from slang_core.common import Formula
from slang_core.semantic import Composition, Concept, SemanticSpace, SemanticVector

Address: TypeAlias = str | int


@dataclass(frozen=True)
class Calculation:
    """The operation and operand that produced a derived value."""

    kind: Formula
    operand: Address | None


Expected: TypeAlias = Address | Calculation | tuple[SemanticVector, ...] | None


@dataclass(frozen=True)
class Presence:
    """Existence of a retained address is branch-local."""


@dataclass(frozen=True)
class Parents:
    """A branch's inferred inheritance links, separate from observed fields."""


Axis: TypeAlias = Address | Presence | Parents
Attribute: TypeAlias = tuple[Address, Axis]


Values: TypeAlias = Address | frozenset[Address] | SemanticVector | None


def members(value: Values) -> frozenset[Address]:
    if isinstance(value, SemanticVector):
        return frozenset(value.coordinates)
    if isinstance(value, frozenset):
        return value
    return frozenset() if value is None else frozenset({value})


def _vector(value: Values) -> SemanticVector:
    if isinstance(value, SemanticVector):
        return value
    return SemanticVector(dict.fromkeys(members(value), 1))


def pack(values: Iterable[Address] | SemanticVector) -> Values:
    """Compact unit coordinates without changing signed magnitudes."""
    if isinstance(values, SemanticVector):
        values = values.sparse()
        if any(v != 1 for v in values.coordinates.values()):
            return values
        values = values.coordinates
    values = frozenset(values)
    if len(values) == 1:
        return next(iter(values))
    return values or None


class ConceptHeap:
    def __init__(self, vocabulary: Mapping[str, Concept]):
        self.introduced: set[str] = set()
        self._spaces = {}
        self._vocabulary = vocabulary
        self._definitions = vocabulary
        self._meanings: dict[str, SemanticVector] = {}
        self._dynamic: dict[int, SemanticVector] = {}
        self._edges: dict[Address, dict[Axis, Values]] = {}
        self._static_refs: Counter[int] = Counter()
        self._roots: frozenset[int] = frozenset()
        self._calculations: dict[int, Calculation] = {}
        self.conditional: set[int] = set()
        self._origins: dict[int, Composition] = {}
        self._instances: dict[str, dict[int, None]] = {}
        self._by_origin: dict[Composition, dict[int, None]] = {}
        self._subjects: set[int] = set()
        self._next = 0
        self._temporary: set[int] | None = None

    @cached_property
    def space(self):
        return SemanticSpace(tuple(self._definitions.values()))

    def snapshot(self):
        """Detach mutable addresses so a partial result survives task cancellation."""
        result = copy(self)
        # Semantic values, definitions and spaces are immutable. Detach mutable
        # address indexes and fact tables, which cancellation/collection mutate.
        for name in (
            "_spaces",
            "_meanings",
            "_dynamic",
            "_calculations",
            "_origins",
            "_static_refs",
        ):
            setattr(result, name, getattr(self, name).copy())
        for name in ("_edges", "_instances", "_by_origin"):
            setattr(
                result,
                name,
                {key: value.copy() for key, value in getattr(self, name).items()},
            )
        result.introduced = self.introduced.copy()
        result.conditional = self.conditional.copy()
        result._subjects = self._subjects.copy()
        result._temporary = None
        return result

    def uses(self, concepts: Mapping[str, Concept]) -> bool:
        return concepts is self._vocabulary or concepts is self._definitions

    def introduce(self, identifiers: Iterable[str]) -> None:
        """Register empty descriptions; their observed attributes remain branch-local."""
        additions = {
            key: Concept(key) for key in identifiers if key not in self._definitions
        }
        if not additions:
            return
        space = SemanticSpace((*self._definitions.values(), *additions.values()))
        self.introduced.update(additions)
        self._spaces.clear()
        self._definitions = space.concepts
        self.space = space

    def space_for(self, local=None):
        links = []
        for key in sorted(self.introduced):
            parents = (local or {}).get((key, Parents()), self.local(key, Parents()))
            links.append((key, tuple(sorted(members(parents)))))
        links = tuple(links)
        if not any(parents for _, parents in links):
            return self.space
        if links not in self._spaces:
            parents = dict(links)
            self._spaces[links] = SemanticSpace(
                tuple(
                    replace(c, labels=frozenset(parents[c.id]))
                    if c.id in parents
                    else c
                    for c in self.space.concepts.values()
                )
            )
        return self._spaces[links]

    def observations(self, subject, local=None):
        """Explicit fields only; inferred parents must not become new evidence."""
        fields = dict(self._edges.get(subject, {}))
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
            if address in self._origins:
                return (
                    self._origins[address].materialize(address).meaning(space.concepts)
                )
        if isinstance(address, str):
            if address not in self._meanings:
                self._meanings[address] = self._definitions[address].meaning(
                    self._definitions
                )
            return self._meanings[address]
        return self._dynamic[address]

    def labels(self, subject: Address) -> frozenset[str]:
        if isinstance(subject, str):
            return self._definitions[subject].labels
        if subject in self._origins:
            return self._origins[subject].labels
        return frozenset()

    def local(self, subject: Address, attribute: Axis) -> Values:
        return self._edges.get(subject, {}).get(attribute)

    def facts(self):
        """Freeze the published prefix for later evaluation of an input."""
        return frozenset(
            ((subject, axis), value)
            for subject, fields in self._edges.items()
            for axis, value in fields.items()
        )

    def with_facts(self, facts):
        """Read-only evaluation view with an earlier prefix and shared addresses."""
        view = copy(self)
        view._edges = {}
        for (subject, axis), value in facts:
            view._edges.setdefault(subject, {})[axis] = value
        return view

    def _definition(self, subject, concepts=None):
        if isinstance(subject, str):
            return (concepts or self._definitions)[subject]
        origin = self._origins.get(subject)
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
            fields = dict(self._edges.get(source, {}))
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
        return axis in self._definition(subject).resolved_attributes(self._definitions)

    def has_attribute(self, subject, attribute, overrides=None):
        if isinstance(attribute, (Presence, Parents)):
            return self.field(subject, attribute, overrides).coordinates != {}
        return attribute in self.resolved_attributes(subject, overrides)

    def stored_subjects(self) -> set[Address]:
        """Addresses with published facts, excluding calculated vectors."""
        return {s for s in self._edges if isinstance(s, str) or s in self._origins}

    def references(self, subject: Address) -> Iterator[Address]:
        """Follow stored and declared links when finding snapshot dependencies."""
        for values in self._edges.get(subject, {}).values():
            yield from members(values)
        if isinstance(subject, str):
            definition = self._definitions[subject]
            for values in definition.attributes.values():
                yield from values
        elif subject not in self._origins and subject in self._dynamic:
            for coordinate in self._dynamic[subject].coordinates:
                if isinstance(coordinate, tuple):
                    yield coordinate[1]

    def observed_axes(self, subject: Address, local: Mapping[Attribute, Values]):
        """Owned fields, without resolving or calculating their values."""
        sources = {subject}
        if isinstance(subject, str):
            sources.update(self._definitions[subject].identities(self._definitions))
        axes = {k for s in sources for k in self._edges.get(s, ())}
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
        return self._temporary is not None and address in self._temporary

    def has_facts(
        self, address: Address, local: Mapping[Attribute, Values] | None = None
    ) -> bool:
        """Negative coordinates are evidence too. Absent overrides mask stored facts."""
        if not local:
            return bool(self._edges.get(address))
        return any(
            s == address and v is not None for (s, _), v in local.items()
        ) or any((address, axis) not in local for axis in self._edges.get(address, ()))

    def allocate(
        self, meaning: SemanticVector, *, calculation: Calculation | None = None
    ) -> int:
        if self._temporary is None:
            raise RuntimeError("Allocate inside a temporary scope")
        address = self._next
        self._next += 1
        self._dynamic[address] = meaning.sparse()
        self._temporary.add(address)
        if calculation is not None:
            if calculation.operand is not None:
                self.meaning(calculation.operand)
            self._calculations[address] = calculation
        return address

    def compose(self, expression: Composition) -> Address:
        """Intern exact construction values locally. The index is not a GC root."""
        known = self.lookup(expression)
        if known is not None:
            return known
        return self.create(expression)

    def create(self, expression: Composition) -> int:
        """Allocate a distinct subject even for an already known description."""
        concept = expression.materialize(self._next)
        address = self.allocate(concept.meaning(self._definitions))
        self._origins[address] = expression
        self._by_origin.setdefault(expression, {})[address] = None
        for label in expression.labels:
            self._instances.setdefault(label, {})[address] = None
        return address

    def lookup(self, expression: Composition) -> int | None:
        return next(iter(self._by_origin.get(expression, ())), None)

    def origin(self, address: Address) -> Composition:
        return (
            Composition(frozenset({address}))
            if isinstance(address, str)
            else self._origins[address]
        )

    def instances(self, label: str) -> tuple[int, ...]:
        return tuple(self._instances.get(label, {}))

    def derive(self, meaning: SemanticVector, edges: Mapping[Address, Address]) -> int:
        for key, value in edges.items():
            self.meaning(key)
            self.meaning(value)
        address = self.allocate(meaning)
        self._edges[address] = dict(edges)
        return address

    def materialize(self, value: Address | Composition) -> Address:
        return self.compose(value) if isinstance(value, Composition) else value

    def matches(self, actual: Values, expected: Expected) -> bool:
        if isinstance(expected, Calculation):
            return any(self._calculations.get(v) == expected for v in members(actual))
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

    def _discard(self, address: int) -> None:
        self.conditional.discard(address)
        if origin := self._origins.pop(address, None):
            del self._by_origin[origin][address]
            if not self._by_origin[origin]:
                del self._by_origin[origin]
            for label in origin.labels:
                index = self._instances[label]
                del index[address]
                if not index:
                    del self._instances[label]
        self._calculations.pop(address, None)
        del self._dynamic[address]
        self._edges.pop(address, None)

    @contextmanager
    def temporary(self) -> Iterator[None]:
        if self._temporary is not None:
            raise RuntimeError("Nested temporary scope")
        self._temporary = set()
        try:
            yield
        finally:
            for address in self._temporary:
                self._discard(address)
            self._temporary = None

    def commit(
        self,
        changes: Mapping[Attribute, Values],
        roots: Iterable[Address] = (),
        *,
        subjects: set[Address] | None = None,
    ) -> None:
        """Validate a whole patch before publication. None removes a binding."""
        roots = tuple(roots)
        for root in roots:
            self.meaning(root)
        for (subject, key), value in changes.items():
            self.meaning(subject)
            if isinstance(key, (str, int)):
                self.meaning(key)
            for ref in members(value):
                self.meaning(ref)
        external = frozenset(root for root in roots if isinstance(root, int))
        dirty = external != self._roots
        self._roots = external
        for (subject, key), value in changes.items():
            old = self._edges.get(subject, {}).get(key)
            clear = value is None
            previous = members(old)
            refs = members(value)
            if old == value and (old is None) == clear:
                continue
            edges = self._edges.setdefault(subject, {})
            if isinstance(subject, str):
                # Each static edge owns a reference to both its key and value.
                if isinstance(key, int) and (old is None or clear):
                    self._adjust(key, 1 if old is None else -1)
                    dirty = True
                for ref in previous ^ refs:
                    if isinstance(ref, int):
                        self._adjust(ref, 1 if ref in refs else -1)
                        dirty = True
            elif isinstance(key, int) or any(
                isinstance(ref, int) for ref in previous ^ refs
            ):
                dirty = True
            if clear:
                edges.pop(key, None)
                if not edges:
                    del self._edges[subject]
            else:
                edges[key] = value
            # A statement about a compound publishes that subject. Derived
            # values and temporary expressions do not own their lifetime.
            if subject in self._origins:
                if not edges:
                    self._subjects.discard(subject)
                elif subjects is None or subject in subjects:
                    self._subjects.add(subject)
                dirty = True
        if dirty and self._dynamic:
            self._collect()

    def _adjust(self, address: int, delta: int) -> None:
        self._static_refs[address] += delta
        if not self._static_refs[address]:
            del self._static_refs[address]

    def _collect(self) -> None:
        pending = list(self._static_refs)
        pending.extend(self._roots)
        pending.extend(self._subjects)
        live: set[int] = set()
        while pending:
            subject = pending.pop()
            if subject in live:
                continue
            live.add(subject)
            calculation = self._calculations.get(subject)
            if calculation and isinstance(calculation.operand, int):
                pending.append(calculation.operand)
            for key, value in self._edges.get(subject, {}).items():
                if isinstance(key, int):
                    pending.append(key)
                pending.extend(ref for ref in members(value) if isinstance(ref, int))
        if self._temporary is not None:
            self._temporary.difference_update(live)
            live.update(self._temporary)
        for address in self._dynamic.keys() - live:
            self._discard(address)
