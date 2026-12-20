"""Resolve construction values only at the dialogue boundary."""

from dataclasses import replace

from slang.memory import Address, Attribute, ConceptHeap, Patch, members, pack
from slang.semantic import Composition, Exclusion

from ._operations import Effect


def _subjects(heap: ConceptHeap, term: Address | Composition) -> tuple[Address, ...]:
    if isinstance(term, int):
        return (term,)
    if isinstance(term, Composition):
        exact = heap.lookup(term)
        if exact is not None:
            return (exact,)
        return tuple(
            dict.fromkeys(
                ref
                for label in sorted(term.labels)
                for ref in (label, *heap.instances(label))
            )
        )
    return (term, *heap.instances(term))


def requests_for(heap: ConceptHeap, read: Effect, conditions: tuple[Effect, ...]):
    """Resolve exact names first. Otherwise require matching facts in each branch."""
    for subject in _subjects(heap, read.target):
        filters: set[tuple[Attribute, Address | Exclusion | None]] = set()
        if isinstance(read.target, Composition):
            definition = heap.origin(subject).properties
            for axis, value in read.target.properties:
                if (axis, value) not in definition:
                    filters.add(((subject, axis), value))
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
) -> tuple[tuple[Effect, ...], Patch] | None:
    """Allocate only terms participating in writes. Initialize each new subject once."""
    bound = []
    initial = {}
    for effect in effects:
        target = effect.target
        if isinstance(target, Composition):
            address = heap.compose(target)
            if heap.is_temporary(address):
                for axis, value in target.properties:
                    initial[address, axis] = pack(
                        members(initial.get((address, axis)))
                        | {heap.materialize(value)}
                    )
            target = address
        elif isinstance(target, str):
            target = bare[target]
            if target is None:
                return None
        value = effect.value
        if value is not None:
            value = heap.materialize(value)
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), frozenset(initial.items())
