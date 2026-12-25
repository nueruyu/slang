"""Resolve construction values only at the dialogue boundary."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import fsum

from slang_core.memory import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Presence,
    Removals,
    Values,
    members,
)
from slang_core.relational import ACTIONS
from slang_core.semantic import Composition, TurnProjections, match_terms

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


def _references(heap: ConceptHeap, term: _Term):
    for subject in _subjects(heap, term):
        required = term.changes if isinstance(term, Composition) else ()
        filters = {_condition(subject, p.attribute, p.kind, p.value) for p in required}
        if subject in heap.conditional:
            filters.add(((subject, Presence()), subject))
        yield subject, frozenset(filters)


def requests_for(heap: ConceptHeap, read: Effect, conditions: tuple[Effect, ...]):
    """Test modifiers against current facts in each visible history."""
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


@dataclass(frozen=True)
class _Binding:
    subject: Address
    log_mass: float = 0.0
    fresh: bool = False


def attribute_inputs(state, subjects):
    """Include branch-local overrides for every candidate being compared."""
    if not state.branches:
        return set()
    possible = {}
    for group in state.branches:
        for patch in group:
            for key, value in patch:
                possible.setdefault(key[0], {}).setdefault(key, set()).update(
                    members(value)
                )
    pending = list(subjects)
    seen = set()
    inputs = set()
    while pending:
        subject = pending.pop()
        if subject in seen:
            continue
        seen.add(subject)
        if isinstance(subject, str):
            pending.extend(state.heap.labels(subject))
        pending.extend(state.heap.references(subject))
        for key, values in possible.get(subject, {}).items():
            inputs.add(key)
            pending.extend(values)
    return inputs


def remembered_fit(projections, heap, request, address, local):
    """Resolve a stored value with the attributes of this world only."""

    def resolve(ref):
        if isinstance(ref, int):
            labels = heap.labels(ref)
            if not labels:
                return None, {}
            term = Composition(labels)
        else:
            term = ref
        return term, heap.observed_attributes(ref, local)

    return match_terms(
        projections,
        request,
        address,
        candidate_attributes=heap.observed_attributes(address, local)
        if isinstance(address, str)
        else None,
        resolve=resolve,
    )


class SubjectChoices:
    """One candidate pool and one fresh address per term for the whole turn."""

    def __init__(self, state, readings: Sequence[Interpretation]):
        self.heap = state.heap
        self.prior = state.reference_prior
        terms = dict.fromkeys(e.target for r in readings for e in r.effects)
        self.pool = {term: _subjects(self.heap, term) for term in terms}
        self.fresh: dict[_Term, int] = {}
        self.projections = TurnProjections(self.heap.space)

    def dependencies(self, state):
        pool = {s for subjects in self.pool.values() for s in subjects}
        return attribute_inputs(state, pool)

    def _visible(self, subject, local):
        if subject in self.heap.conditional:
            return local.get((subject, Presence())) == subject
        return self.heap.has_facts(subject, local)

    def _new(self, term, existing):
        if isinstance(term, str) and term not in existing:
            return term
        if term not in self.fresh:
            description = self.heap.origin(term) if isinstance(term, str) else term
            self.fresh[term] = self.heap.create(description)
        return self.fresh[term]

    def bindings(self, term, local):
        if isinstance(term, int):
            if term in self.heap.conditional and not self._visible(term, local):
                return ()
            return (_Binding(term),)
        existing = tuple(s for s in self.pool[term] if self._visible(s, local))
        fits = (
            remembered_fit(self.projections, self.heap, term, s, local)
            for s in existing
        )
        contributions = tuple(fit.contribution if fit else 0.0 for fit in fits)
        first, *weights = self.prior.log_weights(contributions)
        new = self._new(term, existing)
        return (
            _Binding(new, first, fresh=isinstance(new, int)),
            *(_Binding(s, w) for s, w in zip(existing, weights, strict=True)),
        )


def bind_writes(state, effects, choices, local):
    """Inherit the parent weight for every compatible binding."""
    heap = state.heap
    if any(
        e.value in heap.conditional and local.get((e.value, Presence())) is None
        for e in effects
    ):
        return
    terms = tuple(dict.fromkeys(e.target for e in effects))
    for selected in product(*(choices.bindings(t, local) for t in terms)):
        targets = {t: option.subject for t, option in zip(terms, selected, strict=True)}
        fresh = frozenset(option.subject for option in selected if option.fresh)
        bound, initial = _bind(heap, effects, targets, local)
        for term, subject in targets.items():
            if isinstance(term, Composition):
                initial.update(replace(p, target=subject) for p in term.changes)
        conflicts = set()
        setup = _compatible_effects(tuple(initial), conflicts)
        checked = _compatible_effects(bound, conflicts)
        if not conflicts:
            yield (
                checked,
                targets,
                setup,
                fresh,
                fsum(option.log_mass for option in selected),
            )


def _bind(
    heap: ConceptHeap,
    effects: tuple[Effect, ...],
    selected: dict[_Term, Address],
    local: Mapping[Attribute, Values],
):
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
        target = selected[effect.target]
        value = materialize(effect.value) if effect.value is not None else None
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), initial
