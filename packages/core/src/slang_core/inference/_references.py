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
)
from slang_core.relational import ACTIONS
from slang_core.semantic import Composition

from ._effects import _compatible_effects
from ._operations import Effect, Interpretation


def _subjects(heap: ConceptHeap, term: Address | Composition) -> tuple[Address, ...]:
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


def _references(heap: ConceptHeap, term: _Term):
    for subject in _subjects(heap, term):
        required = (
            term.changes - heap.origin(subject).changes
            if isinstance(term, Composition)
            else ()
        )
        filters = {_condition(subject, p.attribute, p.kind, p.value) for p in required}
        if subject in heap.conditional:
            filters.add(((subject, Presence()), subject))
        yield subject, frozenset(filters)


def requests_for(heap: ConceptHeap, read: Effect, conditions: tuple[Effect, ...]):
    """Match construction history and current facts without hiding other subjects."""
    for subject, required in _references(heap, read.target):
        filters = set(required)
        for condition in conditions:
            if condition.value is None:
                break
            target = subject if condition.target == read.target else condition.target
            value = condition.value
            if isinstance(target, Composition):
                target = heap.lookup(target)
            if isinstance(value, Composition):
                value = heap.lookup(value)
            if target is None or value is None:
                break
            filters.add(_condition(target, condition.attribute, condition.kind, value))
        else:
            yield (subject, read.attribute), frozenset(filters)


def subject_choices(heap: ConceptHeap, readings: Sequence[Interpretation]) -> _Choices:
    """Freeze references before creating the first instance of any new term."""
    choices = {}
    for reading in readings:
        for effect in reading.effects:
            term = effect.target
            if term in choices:
                continue
            if isinstance(term, Composition) and heap.lookup(term) is None:
                # First formation is unchanged. No prior for a new individual.
                choices[term] = ((term, frozenset()),)
            else:
                choices[term] = tuple(_references(heap, term))
    return choices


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
    terms = tuple(dict.fromkeys(e.target for e in effects))

    def candidates(term):
        if isinstance(term, Composition):
            known = heap.lookup(term)
            if known in heap.conditional and not heap.matches(
                local.get((known, Presence())), known
            ):
                yield term
                return
        for address, filters in choices[term]:
            if heap.matches_all(filters, local):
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

    def materialize(term: Address | Composition) -> Address:
        address = heap.materialize(term)
        if isinstance(term, Composition) and (
            heap.is_temporary(address)
            or (
                address in heap.conditional and local.get((address, Presence())) is None
            )
        ):
            initial.update(replace(p, target=address) for p in term.changes)
        return address

    for effect in effects:
        target = materialize(selected[effect.target])
        value = materialize(effect.value) if effect.value is not None else None
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), tuple(initial)
