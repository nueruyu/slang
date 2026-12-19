"""Resolve conditional reads backwards, without enumerating whole worlds."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from slang.semantic import Exclusion

from ._heap import Address, Attribute, ConceptHeap
from ._pending import Alternatives

Conditions = frozenset[tuple[Attribute, Address | Exclusion | None]]


@dataclass(frozen=True)
class _Request:
    # A tuple is an unresolved attribute. A scalar is its latest value.
    result: Attribute | Address
    conditions: Conditions

    def restrict(self, patch: Mapping[Attribute, Address | None], heap: ConceptHeap):
        result = self.result
        if isinstance(result, tuple) and result in patch:
            result = heap.positive(patch[result])
            if result is None:
                return None
        remaining = set()
        for key, value in self.conditions:
            if key not in patch:
                remaining.add((key, value))
            elif not heap.matches(patch[key], value):
                return None
        return _Request(result, frozenset(remaining))


def _resolve_filtered(
    heap: ConceptHeap,
    requests: Iterable[tuple[Attribute, Conditions]],
    groups: list[Alternatives],
    keys: set[Attribute],
) -> Address | None:
    # Only the outstanding questions distinguish histories. Once a newer
    # observation fixes an answer or a condition, older writes cannot affect it.
    states = {frozenset(_Request(key, conditions) for key, conditions in requests)}
    stable = None
    for group in reversed(groups):
        if group == stable:
            continue
        next_states = set()
        for branch in group:
            patch = dict(branch)
            for state in states:
                remaining = frozenset(
                    new
                    for request in state
                    if (new := request.restrict(patch, heap)) is not None
                )
                if not remaining:
                    return None
                next_states.add(remaining)
        stable = group if states == next_states else None
        states = next_states
    base = {k: heap.read(*k) for k in keys}
    answers = set()
    for state in states:
        matches = {
            new.result
            for request in state
            if (new := request.restrict(base, heap)) is not None
        }
        if len(matches) != 1:
            return None
        answers.update(matches)
    return answers.pop() if len(answers) == 1 else None
