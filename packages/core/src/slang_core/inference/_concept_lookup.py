"""Resolve construction values only at the dialogue boundary."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from slang_core.inference.ports._concept_store import ConceptStore
from slang_core.models.common import variables
from slang_core.models.memory import (
    Address,
    Attribute,
    Calculation,
    Presence,
    Values,
    members,
)
from slang_core.models.possibility import combinations
from slang_core.models.relational._bound_operation import BoundOperation
from slang_core.models.relational._writes import _compatible_writes
from slang_core.models.semantic import (
    Composition,
    SemanticVector,
    TurnProjections,
    evaluate,
    match_terms,
)


def _verification_subjects(
    heap: ConceptStore, term: Address | Composition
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


def _references(heap: ConceptStore, term: _Term):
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
    heap: ConceptStore, read: BoundOperation, conditions: tuple[BoundOperation, ...]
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
class _Selection:
    subject: Address
    candidates: tuple[Address, ...] = ()
    fresh: bool = False


def attribute_inputs(state, subjects):
    """Include branch-local overrides for every candidate being compared."""
    possible = {}
    for patch in state.possible_changes():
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


class WorldMeaning:
    """Read meanings and observed attributes from one world."""

    def __init__(self, heap, local):
        self.heap = heap
        self.local = local

    def resolve(self, concept):
        if isinstance(concept, int):
            labels = self.heap.labels(concept)
            term = Composition(labels) if labels else self.heap.meaning(concept)
        else:
            term = concept
        return term, self.heap.observed_attributes(concept, self.local)


def remembered_fit(projections, heap, request, address, local):
    """Resolve a stored value with the attributes of this world only."""
    space = heap.space_for(local)
    if projections.space is not space:
        projections = TurnProjections(space)
    return match_terms(
        projections,
        request,
        address,
        candidate_attributes=heap.observed_attributes(address, local)
        if isinstance(address, str)
        else None,
        resolve=WorldMeaning(heap, local),
    )


class StoredConceptComparison:
    """Compare a request with concepts visible in this memory."""

    def __init__(self, state):
        self.state = state
        self.projections = TurnProjections(state.heap.space)

    def dependencies(self, term, address):
        return attribute_inputs(self.state, {address, term})

    def compare(self, term, address, local):
        return remembered_fit(self.projections, self.state.heap, term, address, local)


class ConceptLookup:
    """Look up candidates from the common prefix and the current path only."""

    def __init__(self, state, *, fresh=None, comparison=StoredConceptComparison):
        self.heap = state.heap
        self.weights = state.selection_weights
        self.prefix = self.heap.stored_subjects()
        self.fresh: dict[_Term, int] = {} if fresh is None else fresh
        self.comparison = comparison(state)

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
            fit = self.comparison.compare(term, term, local)
            if fit is not None:
                yield term, fit.contribution
        for subject in sorted(self.prefix | {s for s, _ in local}, key=repr):
            if self._visible(subject, local):
                fit = self.comparison.compare(term, subject, local)
                if fit is not None:
                    yield subject, fit.contribution

    def available(self, address, local):
        return address not in self.heap.conditional or self._visible(address, local)

    def selections(self, term, local):
        if isinstance(term, int):
            return (_Selection(term),) if self.available(term, local) else ()
        options = dict(self.contributions(term, local))
        existing = tuple(options)
        new = self._new(term, existing)
        return (
            _Selection(new, existing, fresh=isinstance(new, int)),
            *(_Selection(s, existing) for s in existing),
        )


def select_concepts(state, operations, choices, local):
    """Inherit the parent weight for every compatible binding."""
    heap = state.heap
    if any(
        e.value in heap.conditional and local.get((e.value, Presence())) is None
        for e in operations
    ):
        return
    terms = tuple(dict.fromkeys(e.target for e in operations))
    for selected in combinations(choices.selections(t, local) for t in terms):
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
                tuple(option.candidates for option in selected),
            )


def _bind(
    heap: ConceptStore,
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
