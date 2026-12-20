"""Resolve construction values only at the dialogue boundary."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import product

from slang_core.memory import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Expected,
    Presence,
    Removals,
    Values,
    members,
)
from slang_core.relational import ACTIONS
from slang_core.semantic import Composition, Reference

from ._effects import _compatible_effects
from ._operations import Effect, Interpretation


def _subjects(heap: ConceptHeap, term: Address | Composition) -> tuple[Address, ...]:
    if isinstance(term, Reference):
        return tuple(heap.matching(term.labels))
    if isinstance(term, int):
        return (term,)
    if isinstance(term, Composition):
        # All direct labels constrain the same subject.
        indexes = [{label, *heap.instances(label)} for label in term.labels]
        return tuple(sorted(set.intersection(*indexes), key=repr)) if indexes else ()
    return (term, *heap.instances(term))


def _condition(subject, axis, action, value):
    edit = ACTIONS[action]
    if edit.member is None:
        return (subject, axis), Calculation(action, value)
    return (subject, Removals(axis) if edit.member == "remove" else axis), value


_Term = Address | Composition
_Filters = frozenset[tuple[Attribute, Expected]]
_Choices = dict[_Term, tuple[tuple[_Term, _Filters], ...]]


def references_for(heap: ConceptHeap, term: _Term):
    for subject in _subjects(heap, term):
        required = ()
        if isinstance(term, Reference):
            required = term.changes
        elif isinstance(term, Composition):
            required = term.changes - heap.origin(subject).changes
        filters = {_condition(subject, p.attribute, p.kind, p.value) for p in required}
        if subject in heap.conditional:
            filters.add(((subject, Presence()), subject))
        yield subject, frozenset(filters)


def requests_for(heap: ConceptHeap, read: Effect, conditions: tuple[Effect, ...]):
    """Bind all descriptions of one question to the same pre-update world."""
    terms = tuple(
        dict.fromkeys(
            term
            for term in _terms(conditions)
            if isinstance(term, Reference) and term != read.target
        )
    )
    choices = tuple(tuple(references_for(heap, term)) for term in terms)
    for subject, required in references_for(heap, read.target):
        for selection in product(*choices):
            selected = {read.target: subject}
            filters = set(required)
            for term, (address, extra) in zip(terms, selection, strict=True):
                selected[term] = address
                filters.update(extra)

            def resolve(term):
                if term in selected:
                    return selected[term]
                return heap.lookup(term) if isinstance(term, Composition) else term

            for condition in conditions:
                target, value = resolve(condition.target), resolve(condition.value)
                if target is None or value is None:
                    break
                filters.add(
                    _condition(target, condition.attribute, condition.kind, value)
                )
            else:
                yield (subject, read.attribute), frozenset(filters)


def _terms(effects):
    for effect in effects:
        yield effect.target
        if isinstance(effect.value, Reference):
            yield effect.value


def subject_choices(heap: ConceptHeap, readings: Sequence[Interpretation]) -> _Choices:
    """Freeze references before creating the first instance of any new term."""
    choices = {}
    for reading in readings:
        for term in _terms(reading.effects):
            if term in choices:
                continue
            if type(term) is Composition and heap.lookup(term) is None:
                choices[term] = ((term, frozenset()),)
            else:
                choices[term] = tuple(references_for(heap, term))
    for term in choices:
        if isinstance(term, Reference) and term.introduce:
            fresh = heap.create(Composition(term.labels))
            choices[term] += ((fresh, frozenset()),)
    return choices


def _compatible_description(heap, subject, changes, local):
    """A missing property can be learned. Explicit exclusions still constrain it."""
    for change in changes:
        values = members(heap.read(subject, change.attribute, local))
        removed = members(heap.read(subject, Removals(change.attribute), local))
        if change.kind == "include":
            if change.value in removed or (values and change.value not in values):
                return False
        elif change.kind == "remove" and change.value in values:
            return False
    return True


def bind_writes(
    heap: ConceptHeap,
    effects: tuple[Effect, ...],
    choices: _Choices,
    local: Mapping[Attribute, Values],
) -> Iterator[tuple[tuple[Effect, ...], tuple[Effect, ...]]]:
    """Resolve each distinct subject once in the current pre-turn history."""
    # Raw references must already exist. Only a construction may introduce
    # a new instance in a world where it has not yet been observed.
    for effect in effects:
        if (
            effect.value in heap.conditional
            and local.get((effect.value, Presence())) is None
        ):
            return
    terms = tuple(dict.fromkeys(_terms(effects)))

    def candidates(term):
        if type(term) is Composition:
            known = heap.lookup(term)
            if known in heap.conditional and not heap.matches(
                local.get((known, Presence())), known
            ):
                yield term
                return
        for address, filters in choices[term]:
            if isinstance(term, Reference):
                if (
                    address in heap.conditional
                    and local.get((address, Presence())) is None
                ):
                    continue
                if _compatible_description(heap, address, term.changes, local):
                    yield address
            elif heap.matches_all(filters, local):
                yield address

    options = (candidates(t) for t in terms)
    for selected in product(*options):
        bound, initial = _bind(
            heap, effects, dict(zip(terms, selected, strict=True)), local
        )
        conflicts = set()
        checked = _compatible_effects(bound, conflicts)
        if not conflicts:
            yield checked, initial


def _bind(
    heap: ConceptHeap,
    effects: tuple[Effect, ...],
    selected: dict[_Term, _Term],
    local: Mapping[Attribute, Values],
) -> tuple[tuple[Effect, ...], tuple[Effect, ...]]:
    bound = []
    initial = set()

    def materialize(term, binding):
        address = heap.materialize(binding)
        if isinstance(term, Composition) and (
            isinstance(term, Reference)
            or heap.is_temporary(address)
            or (
                address in heap.conditional and local.get((address, Presence())) is None
            )
        ):
            initial.update(replace(p, target=address) for p in term.changes)
        return address

    for effect in effects:
        target = materialize(effect.target, selected[effect.target])
        value = effect.value
        if value is not None:
            binding = selected[value] if isinstance(value, Reference) else value
            value = materialize(value, binding)
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), tuple(initial)
