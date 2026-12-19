"""Evaluate candidate effects against a single pre-turn snapshot."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

from slang.memory import Address, Attribute, Evidence, Patch, State
from slang.scoring import compatible_readings
from slang.semantic import combine_values

from ._operations import Effect, Interpretation
from ._references import bind_writes, requests_for


@dataclass(frozen=True)
class Execution:
    _readings: tuple[Interpretation, ...] | Callable[[], tuple[Interpretation, ...]]
    committed: Patch = frozenset()
    answer: Address | None = None
    query: bool = False
    unresolved: bool = False

    @cached_property
    def readings(self) -> tuple[Interpretation, ...]:
        return self._readings() if callable(self._readings) else self._readings


def execute(
    state: State, readings: tuple[Interpretation, ...], *, question: bool = False
) -> Execution:
    viable = [r for r in readings if r.viable]
    supported = compatible_readings(
        [tuple(c.affinity for c in r.comparisons) for r in viable]
    )
    viable = [r for r, keep in zip(viable, supported, strict=True) if keep]
    if not viable:
        return Execution(readings, unresolved=True)
    if question or any(e.kind == "read" for r in readings for e in r.effects):
        return Execution(readings, query=True, answer=_query(state, viable))

    if not any(r.effects for r in viable):
        return Execution(readings, unresolved=len({r.expression for r in viable}) > 1)
    with state.heap.temporary():
        return _update(state, readings, viable)


def _query(state: State, readings: list[Interpretation]) -> Address | None:
    requests = []
    for reading in readings:
        reads = {e for e in reading.effects if e.kind == "read"}
        if len(reads) != 1:
            return None
        conditions = tuple(e for e in reading.effects if e.kind != "read")
        requests.extend(requests_for(state.heap, reads.pop(), conditions))
    keys = {key for key, _ in requests}
    if len({axis for _, axis in keys}) != 1:
        return None
    if not any(conditions for _, conditions in requests):
        return state.resolve(keys)
    return state.resolve_filtered(requests)


def _update(
    state: State, readings: tuple[Interpretation, ...], viable: list[Interpretation]
) -> Execution:
    # Bind all bare targets against the same pre-turn set of addresses.
    bare = {}
    for r in viable:
        for effect in r.effects:
            target = effect.target
            if isinstance(target, str):
                instances = state.heap.instances(target)
                if not instances or state.heap.has_facts(target):
                    bare[target] = target
                else:
                    bare[target] = (
                        instances[0]
                        if len(instances) == 1 and state.heap.has_facts(instances[0])
                        else None
                    )
    plans = []
    for r in viable:
        plan = bind_writes(state.heap, r.effects, bare)
        if plan is None:
            return Execution(readings, unresolved=True)
        plans.append((r, *plan))
    inputs = {e.key for _, effects, _ in plans for e in effects if e.kind != "assign"}
    snapshots = state.snapshots(inputs, correlated=True)
    derived = {}
    branches = []
    changed = False
    for before, prior in snapshots.items():
        for r, effects, initial in plans:
            snapshot = dict(before)
            snapshot.update(initial)
            writes = _evaluate(state, snapshot, effects, derived)
            if writes is None:
                return Execution(readings, unresolved=True)
            patch = dict(initial) | writes
            changed |= bool(patch)
            # Only pending inputs need to be published again as a correlated group.
            if len(snapshots) > 1:
                patch = dict(before) | patch
            support = Evidence(r.score, tuple(c.affinity for c in r.comparisons))
            branches.append((frozenset(patch.items()), prior | {support}))
    if not changed:
        return Execution(readings)
    changes = state.publish_branches(branches)
    return Execution(readings, changes, unresolved=len({p for p, _ in branches}) > 1)


def _evaluate(
    state: State,
    before: dict[Attribute, Address | None],
    effects: tuple[Effect, ...],
    derived: dict,
) -> dict[Attribute, Address | None] | None:
    patch: dict[Attribute, Address | None] = {}
    heap = state.heap
    for effect in effects:
        key = effect.key
        if effect.kind == "assign":
            patch[key] = effect.value
            continue
        current = before[key]
        if effect.kind == "negate":
            if effect.exclusion is None or effect.value is None:
                return None
            if heap.positive(current) is not None and current != effect.value:
                continue
            if (
                current is not None
                and heap.read(current, effect.exclusion) == effect.value
            ):
                continue
            if effect not in derived:
                derived[effect] = heap.exclude(effect.exclusion, effect.value)
            patch[key] = derived[effect]
            continue
        current = heap.positive(current)
        if current is None or effect.value is None:
            return None
        operation = (effect.kind, current, effect.value)
        if operation not in derived:
            value = combine_values(
                heap.meaning(current), heap.meaning(effect.value), effect.kind
            )
            derived[operation] = heap.allocate(value)
        patch[key] = derived[operation]
    return patch
