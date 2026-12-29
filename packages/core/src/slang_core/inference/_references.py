"""Resolve construction values only at the dialogue boundary."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import product
from math import fsum

from slang_core.common import variables
from slang_core.memory import (
    Address,
    Attribute,
    Calculation,
    ConceptHeap,
    Presence,
    Values,
    members,
)
from slang_core.semantic import (
    Composition,
    SemanticVector,
    TurnProjections,
    evaluate,
    match_terms,
)

from ._bound_operation import BoundOperation
from ._writes import _compatible_writes


def _verification_subjects(
    heap: ConceptHeap, term: Address | Composition
) -> tuple[Address, ...]:
    if isinstance(term, int):
        return (term,)
    if isinstance(term, Composition):
        # All direct labels constrain the same subject.
        indexes = [{label, *heap.instances(label)} for label in term.labels]
        return tuple(sorted(set.intersection(*indexes), key=repr)) if indexes else ()
    return (term, *heap.instances(term))


def condition_for(subject, axis, action, value):
    if variables(action) & {"left", "right"}:
        return (subject, axis), Calculation(action, value)
    # Conditions can carry any weighted components, not a sign-only category.
    results = tuple(
        evaluate(
            action,
            current=SemanticVector({}),
            input=SemanticVector({value: 1})
            if value is not None
            else SemanticVector({}),
        )
    )
    if value is not None:
        results = tuple(
            SemanticVector({value: 0} | dict(row.coordinates)) for row in results
        )
    return (subject, axis), results


_Term = Address | Composition


def _references(heap: ConceptHeap, term: _Term):
    for subject in _verification_subjects(heap, term):
        fields = term.attributes if isinstance(term, Composition) else {}
        filters = {
            ((subject, axis), (SemanticVector(values),))
            for axis, values in fields.items()
        }
        if subject in heap.conditional:
            filters.add(((subject, Presence()), subject))
        yield subject, frozenset(filters)


def verification_requests(
    heap: ConceptHeap, read: BoundOperation, conditions: tuple[BoundOperation, ...]
):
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
            filters.add(
                condition_for(target, condition.attribute, condition.kind, value)
            )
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
    for patch, _ in state.branches:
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
        if isinstance(subject, Composition):
            pending.extend(subject.labels)
            pending.extend(
                value for values in subject.attributes.values() for value in values
            )
            continue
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
            term = Composition(labels) if labels else heap.meaning(ref)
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
    """Look up candidates from the common prefix and the current path only."""

    def __init__(self, state):
        self.heap = state.heap
        self.prior = state.reference_prior
        self.prefix = self.heap.stored_subjects()
        self.fresh: dict[_Term, int] = {}
        self.projections = TurnProjections(self.heap.space)
        self._fit = state.reference_comparison(
            lambda term, address: attribute_inputs(state, {address, term}),
            lambda term, address, local: remembered_fit(
                self.projections, self.heap, term, address, local
            ),
        )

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

    def contributions(self, term, local, *, read_axis=None):
        # Named declarations are readable even without a prior write.
        # They do not create a remembered individual for later statements.
        if (
            read_axis is not None
            and isinstance(term, str)
            and (
                self.heap.read(term, read_axis, local) is not None
                and not self._visible(term, local)
            )
        ):
            fit = self._fit(term, term, local)
            if fit is not None:
                yield term, fit.contribution
        for subject in sorted(self.prefix | {s for s, _ in local}, key=repr):
            if self._visible(subject, local):
                fit = self._fit(term, subject, local)
                if fit is not None:
                    yield subject, fit.contribution

    def available(self, address, local):
        return address not in self.heap.conditional or self._visible(address, local)

    def bindings(self, term, local):
        if isinstance(term, int):
            return (_Binding(term),) if self.available(term, local) else ()
        options = dict(self.contributions(term, local))
        existing = tuple(options)
        first, *weights = self.prior.log_weights(tuple(options.values()))
        new = self._new(term, existing)
        return (
            _Binding(new, first, fresh=isinstance(new, int)),
            *(_Binding(s, w) for s, w in zip(existing, weights, strict=True)),
        )


def _accepts_replacement(heap, operation, local):
    """Rebinding must not repair an invalid operation on the input description."""
    target = operation.target
    if isinstance(target, Composition):
        return operation.attribute in target.attributes or any(
            heap.has_attribute(label, operation.attribute, local)
            for label in target.labels
        )
    return heap.has_attribute(target, operation.attribute, local)


def bind_writes(state, operations, choices, local):
    """Inherit the parent weight for every compatible binding."""
    heap = state.heap
    if any(
        e.value in heap.conditional and local.get((e.value, Presence())) is None
        for e in operations
    ):
        return
    if any(
        e.kind == "input" and not _accepts_replacement(heap, e, local)
        for e in operations
    ):
        return
    terms = tuple(dict.fromkeys(e.target for e in operations))
    for selected in product(*(choices.bindings(t, local) for t in terms)):
        targets = {t: option.subject for t, option in zip(terms, selected, strict=True)}
        fresh = frozenset(option.subject for option in selected if option.fresh)
        bound, initial = _bind(heap, operations, targets, local)
        for term, subject in targets.items():
            if isinstance(term, Composition):
                initial.update(
                    (subject, axis, SemanticVector(values))
                    for axis, values in term.attributes.items()
                )
        conflicts = set()
        setup = tuple(initial)
        checked = _compatible_writes(bound, conflicts)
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
    operations: tuple[BoundOperation, ...],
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
            initial.update(
                (address, axis, SemanticVector(values))
                for axis, values in term.attributes.items()
            )
        return address

    for operation in operations:
        target = selected[operation.target]
        value = materialize(operation.value) if operation.value is not None else None
        bound.append(
            replace(operation, target=target, value=value)
            if target != operation.target or value != operation.value
            else operation
        )
    return tuple(bound), initial
