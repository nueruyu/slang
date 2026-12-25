"""Resolve conditional reads backwards, without enumerating whole worlds."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .._heap import Attribute, ConceptHeap, Values, members
from .._memory import Memory
from .._storage import Alternatives, Conditions
from ._references import ReferenceFits


@dataclass(frozen=True)
class _Request:
    # A tuple is an unresolved attribute. A scalar is its latest value.
    result: Attribute | Values
    conditions: Conditions

    def restrict(self, patch: Mapping[Attribute, Values], heap: ConceptHeap):
        result = self.result
        if isinstance(result, tuple) and result in patch:
            result = patch[result]
            if not members(result):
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
) -> Values:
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


class IndexedMemory(Memory):
    """Use a backwards search when inheritance is independent of the branch."""

    def reference_comparison(self, dependencies, compare):
        return ReferenceFits(dependencies, compare)

    def resolve_filtered(self, requests: list[tuple[Attribute, Conditions]]) -> Values:
        keys = {k for k, _ in requests}
        keys.update(k for _, conditions in requests for k, _ in conditions)
        if self.inherited_inputs(keys):
            return super().resolve_filtered(requests)
        return _resolve_filtered(
            self.heap, requests, self._branches.relevant(keys), keys
        )

    def resolve(self, keys: set[Attribute]) -> Values:
        """Require one agreed set and at least one witness in every history."""
        # Every surviving write is possible: later groups that always replace
        # its key have already removed it during publication.
        groups = self._branches.relevant(keys)
        values = set()
        for group in groups:
            for branch in group:
                for key, value in branch:
                    if key in keys and members(value):
                        values.add(value)
                        if len(values) > 1:
                            return None
        if self.inherited_inputs(keys):
            return super().resolve(keys)
        values.update(self.heap.read(*key) for key in keys)
        values.discard(None)
        if len(values) != 1:
            return None

        # Search backwards for a history with no witness. A clear masks an
        # earlier value. Merge histories needing the same subset of keys.
        missing = {frozenset(keys)}
        for group in reversed(groups):
            missing = {
                needed.difference(patch)
                for patch in map(dict, group)
                for needed in missing
                if not any(members(patch.get(k)) for k in needed)
            }
            if not missing:
                break
        if any(all(self.heap.read(*k) is None for k in needed) for needed in missing):
            return None
        return values.pop()
