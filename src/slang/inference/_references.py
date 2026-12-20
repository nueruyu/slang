"""Resolve construction values only at the dialogue boundary."""

from dataclasses import replace

from slang.memory import Address, Attribute, ConceptHeap
from slang.semantic import Composition

from ._operations import Effect


def _subjects(heap: ConceptHeap, term: Address | Composition) -> tuple[Address, ...]:
    if isinstance(term, int):
        return (term,)
    if isinstance(term, Composition):
        exact = heap.lookup(term)
        if exact is not None:
            return (exact,)
        # All direct labels constrain the same subject.
        indexes = [{label, *heap.instances(label)} for label in term.labels]
        return tuple(sorted(set.intersection(*indexes), key=repr)) if indexes else ()
    return (term, *heap.instances(term))


def requests_for(heap: ConceptHeap, read: Effect, conditions: tuple[Effect, ...]):
    """Resolve exact names first. Otherwise require matching facts in each branch."""
    for subject in _subjects(heap, read.target):
        filters: set[tuple[Attribute, Address | None]] = set()
        if isinstance(read.target, Composition):
            required = read.target.changes - heap.origin(subject).changes
            if any(p.action != "include" for p in required):
                continue
            filters.update(((subject, p.axis), p.value) for p in required)
        for condition in conditions:
            if condition.kind not in {"assign", "include"} or condition.value is None:
                break
            target = subject if condition.target == read.target else condition.target
            value = condition.value
            if isinstance(target, Composition):
                target = heap.lookup(target)
            if isinstance(value, Composition):
                value = heap.lookup(value)
            if target is None or value is None:
                break
            filters.add(((target, condition.attribute), value))
        else:
            yield (subject, read.attribute), frozenset(filters)


def bare_target(heap: ConceptHeap, label: str) -> Address | None:
    """Never choose an arbitrary member of a family for an unqualified write."""
    instances = heap.instances(label)
    if not instances:
        return label
    if len(instances) != 1 or heap.has_facts(label):
        return None
    subject = instances[0]
    return subject if heap.has_facts(subject) else None


def bind_writes(
    heap: ConceptHeap, effects: tuple[Effect, ...], bare: dict[str, Address | None]
) -> tuple[tuple[Effect, ...], tuple[Effect, ...]] | None:
    """Allocate only terms participating in writes. Initialize each new subject once."""
    bound = []
    initial = set()

    def materialize(term: Address | Composition) -> Address:
        address = heap.materialize(term)
        if isinstance(term, Composition) and heap.is_temporary(address):
            initial.update(
                Effect(p.action, address, p.axis, p.value) for p in term.changes
            )
        return address

    for effect in effects:
        target = effect.target
        if isinstance(target, str):
            target = bare[target]
            if target is None:
                return None
        else:
            target = materialize(target)
        value = materialize(effect.value) if effect.value is not None else None
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), tuple(initial)
