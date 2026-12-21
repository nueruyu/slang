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
from slang_core.scoring import meaning_affinity
from slang_core.semantic import Composition, Meaning

from ._effects import _compatible_effects
from ._operations import Effect, Interpretation


def variable(term):
    return isinstance(term, Composition) and term.key is not None


def describe(heap, address, local, axes):
    """Read the requested dimensions only from this possibility."""
    term = heap.origin(address)
    result = Composition(term.labels)
    for axis in axes:
        for key, kind in [(axis, "include"), (Removals(axis), "remove")]:
            for value in members(heap.read(address, key, local)):
                if isinstance(value, str):
                    result = result.modified(axis, value, kind)
    return result


def comparison(heap, term, address, local):
    axes = {e.attribute for e in term.changes}
    actual = describe(heap, address, local, axes)
    return meaning_affinity(
        heap.space,
        Meaning.from_term(heap.space, term),
        Meaning.from_term(heap.space, actual),
    )


def _subjects(heap: ConceptHeap, term: Address | Composition) -> tuple[Address, ...]:
    if variable(term):
        return heap.candidates()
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
        if isinstance(term, Composition) and not variable(term):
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
            if variable(term) and term != read.target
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
        if variable(effect.value):
            yield effect.value


def subject_choices(heap: ConceptHeap, readings: Sequence[Interpretation]) -> _Choices:
    """Freeze references before creating the first instance of any new term."""
    choices = {}
    for reading in readings:
        for term in _terms(reading.effects):
            if term in choices:
                continue
            if (
                isinstance(term, Composition)
                and not variable(term)
                and heap.lookup(term) is None
            ):
                choices[term] = ((term, frozenset()),)
            else:
                choices[term] = tuple(references_for(heap, term))
    for term in choices:
        if variable(term) and term.source is not None:
            # The vocabulary definition and a derivation of it are both operands.
            seed = term.source
            derived = heap.create(Composition({seed}))
            choices[term] = tuple((s, f) for s, f in choices[term] if s != seed) + (
                (seed, frozenset()),
                (derived, frozenset()),
            )
    return choices


def bind_writes(
    heap: ConceptHeap,
    effects: tuple[Effect, ...],
    choices: _Choices,
    local: Mapping[Attribute, Values],
) -> Iterator[tuple[tuple[Effect, ...], tuple[Effect, ...], dict]]:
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
        if isinstance(term, Composition) and not variable(term):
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
        mapping = dict(zip(terms, selected, strict=True))
        bound, initial = _bind(heap, effects, mapping, local)
        conflicts = set()
        checked = _compatible_effects(bound, conflicts)
        if not conflicts:
            alternatives = {}
            for change in initial:
                alternatives.setdefault((change.key, change.value), []).append(change)
            for variant in product(*alternatives.values()):
                yield checked, variant, mapping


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
            variable(term)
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
            binding = selected[value] if variable(value) else value
            value = materialize(value, binding)
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), tuple(sorted(initial, key=repr))
