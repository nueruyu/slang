"""Resolve construction values only at the dialogue boundary."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import fsum

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Presence,
    Removals,
    Values,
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
        # Retained instances inherit only static definitions. Named subjects
        # can additionally inherit live facts through their vocabulary parents.
        pool.update(
            ancestor
            for s in tuple(pool)
            if isinstance(s, str)
            for ancestor in self.heap.space.concepts[s].identities(
                self.heap.space.concepts
            )
        )
        return {
            key
            for group in state.branches
            for patch in group
            for key, _ in patch
            if key[0] in pool
        }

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
        contributions = tuple(
            match_terms(
                self.projections,
                term,
                s if isinstance(s, str) else Composition(self.heap.labels(s)),
                candidate_attributes=self.heap.observed_attributes(s, local),
            ).contribution
            for s in existing
        )
        first, *weights = self.prior.log_weights(contributions)
        new = self._new(term, existing)
        return (
            _Binding(new, first, fresh=isinstance(new, int)),
            *(_Binding(s, w) for s, w in zip(existing, weights, strict=True)),
        )


def bind_writes(state, effects, choices, local):
    """Choose once per distinct subject, then condition on compatible bindings."""
    heap = state.heap
    if any(
        e.value in heap.conditional and local.get((e.value, Presence())) is None
        for e in effects
    ):
        return
    terms = tuple(dict.fromkeys(e.target for e in effects))
    paths = []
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
            paths.append(
                (
                    checked,
                    targets,
                    setup,
                    fresh,
                    fsum(option.log_mass for option in selected),
                )
            )
    if paths:
        total = log_sum_exp(path[-1] for path in paths)
        for bound, targets, initial, fresh, weight in paths:
            yield bound, targets, initial, fresh, weight - total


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
