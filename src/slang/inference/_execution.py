"""Evaluate candidate effects against a single pre-turn snapshot."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from itertools import compress

from slang.memory import (
    Attribute,
    Evidence,
    Patch,
    State,
    Values,
    members,
    pack,
)
from slang.scoring import compatible_readings
from slang.semantic import combine_values

from ._operations import Effect, Interpretation
from ._references import bare_target, bind_writes, requests_for


@dataclass(frozen=True)
class Execution:
    _readings: tuple[Interpretation, ...] | Callable[[], tuple[Interpretation, ...]]
    committed: Patch = frozenset()
    answer: Values = None
    query: bool = False
    unresolved: bool = False

    @cached_property
    def readings(self) -> tuple[Interpretation, ...]:
        return self._readings() if callable(self._readings) else self._readings


def execute(
    state: State, readings: tuple[Interpretation, ...], *, question: bool = False
) -> Execution:
    viable = [r for r in readings if r.viable]
    if not viable:
        return Execution(readings, unresolved=True)
    query = question or any(e.kind == "read" for r in readings for e in r.effects)
    if query or not any(r.effects for r in viable):
        supported = list(compress(viable, _supported(viable)))
        if query:
            return Execution(readings, query=True, answer=_query(state, supported))
        return Execution(
            readings, unresolved=len({r.expression for r in supported}) > 1
        )
    with state.heap.temporary():
        return _update(state, readings, viable)


def _supported(viable: list[Interpretation]) -> tuple[bool, ...]:
    return compatible_readings(
        [tuple(c.affinity for c in r.comparisons) for r in viable]
    )


def _query(state: State, readings: list[Interpretation]) -> Values:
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
    bare = {
        effect.target: bare_target(state.heap, effect.target)
        for reading in viable
        for effect in reading.effects
        if isinstance(effect.target, str)
    }
    plans = []
    for r in viable:
        plan = bind_writes(state.heap, r.effects, bare)
        if plan is None:
            return Execution(readings, unresolved=True)
        plans.append((r, *plan))
    inputs = {e.key for _, effects, _ in plans for e in effects if e.kind != "assign"}
    inputs.update(e.key for _, _, initial in plans for e in initial)
    snapshots = state.snapshots(
        inputs | state.inherited_inputs(inputs), correlated=True
    )
    derived = {}
    branches = []
    subjects = set()
    changed = False
    for before, prior in snapshots.items():
        local = dict(before)
        inherited = {key: state.heap.read(*key, local) for key in inputs}
        eligible = []
        for r, effects, initial in plans:
            setup = _evaluate(state, inherited, initial, derived)
            if setup is None:
                return Execution(readings, unresolved=True)
            current = local | setup
            if all(
                state.heap.has_attribute(e.target, e.attribute, current)
                and (
                    e.value is None
                    or state.heap.has_attribute(e.value, e.attribute, current)
                )
                for e in effects
                if e.kind == "assign"
            ):
                eligible.append((r, effects, setup))
        if not eligible:
            return Execution(readings, unresolved=True)
        supported = _supported([r for r, _, _ in eligible])
        for r, effects, setup in compress(eligible, supported):
            writes = _evaluate(state, inherited | setup, effects, derived)
            if writes is None:
                return Execution(readings, unresolved=True)
            subjects.update(e.target for e in effects)
            patch = setup | writes
            # Drop empty bindings unless clearing would reveal an inherited member.
            for key, value in patch.items():
                if (
                    value == frozenset()
                    and state.heap.read(*key, local | {key: None}) is None
                ):
                    patch[key] = None
            changed |= bool(patch)
            # Only pending inputs need to be published again as a correlated group.
            if len(snapshots) > 1:
                patch = dict(before) | patch
            support = Evidence(tuple(c.affinity for c in r.comparisons))
            branches.append((frozenset(patch.items()), prior | {support}))
    if not changed:
        return Execution(readings)
    changes = state.publish_branches(branches, subjects=subjects)
    return Execution(readings, changes, unresolved=len({p for p, _ in branches}) > 1)


def _evaluate(
    state: State,
    before: dict[Attribute, Values],
    effects: tuple[Effect, ...],
    derived: dict,
) -> dict[Attribute, Values] | None:
    patch: dict[Attribute, Values] = {}
    heap = state.heap
    for effect in effects:
        key = effect.key
        if effect.kind == "assign":
            patch[key] = effect.value if effect.value is not None else frozenset()
            continue
        current = before[key]
        if effect.kind in {"include", "remove"}:
            if effect.value is None:
                return None
            values = members(patch.get(key, current))
            updated = (
                values | {effect.value}
                if effect.kind == "include"
                else values - {effect.value}
            )
            if updated != values:
                # Empty is a computed local result. None would expose the
                # inherited value again when the last member is removed.
                patch[key] = pack(updated) if updated else frozenset()
            continue
        if current is None or isinstance(current, frozenset) or effect.value is None:
            return None
        operation = (effect.kind, current, effect.value)
        if operation not in derived:
            value = combine_values(
                heap.meaning(current), heap.meaning(effect.value), effect.kind
            )
            derived[operation] = heap.allocate(value)
        patch[key] = derived[operation]
    return patch
