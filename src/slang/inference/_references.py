"""Resolve construction values only at the dialogue boundary."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import product

from slang.memory import Address, Attribute, ConceptHeap, Removals
from slang.semantic import Composition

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
    return (subject, Removals(axis) if action == "remove" else axis), value


def requests_for(heap: ConceptHeap, read: Effect, conditions: tuple[Effect, ...]):
    """Match construction history and current facts without hiding other subjects."""
    for subject in _subjects(heap, read.target):
        filters: set[tuple[Attribute, Address | None]] = set()
        if isinstance(read.target, Composition):
            required = read.target.changes - heap.origin(subject).changes
            filters.update(
                _condition(subject, p.axis, p.action, p.value) for p in required
            )
        for condition in conditions:
            if (
                condition.kind not in {"assign", "include", "remove"}
                or condition.value is None
            ):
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


def subject_choices(
    heap: ConceptHeap, readings: Sequence[Interpretation]
) -> dict[str, tuple[Address, ...]]:
    """Freeze the same candidate addresses used by queries before allocating terms."""
    labels = {
        effect.target
        for reading in readings
        for effect in reading.effects
        if isinstance(effect.target, str)
    }
    return {label: _subjects(heap, label) for label in labels}


def bind_writes(
    heap: ConceptHeap,
    effects: tuple[Effect, ...],
    choices: dict[str, tuple[Address, ...]],
) -> Iterator[tuple[tuple[Effect, ...], tuple[Effect, ...]]]:
    """Use one binding per distinct subject throughout a reading."""
    labels = tuple(
        dict.fromkeys(e.target for e in effects if isinstance(e.target, str))
    )
    for selected in product(*(choices[label] for label in labels)):
        yield _bind(heap, effects, dict(zip(labels, selected, strict=True)))


def _bind(
    heap: ConceptHeap, effects: tuple[Effect, ...], bare: dict[str, Address]
) -> tuple[tuple[Effect, ...], tuple[Effect, ...]]:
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
        else:
            target = materialize(target)
        value = materialize(effect.value) if effect.value is not None else None
        bound.append(
            replace(effect, target=target, value=value)
            if target != effect.target or value != effect.value
            else effect
        )
    return tuple(bound), tuple(initial)
