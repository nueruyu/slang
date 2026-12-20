"""Evaluate candidate effects against a single pre-turn snapshot."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from math import isfinite, log

from slang.memory import (
    Attribute,
    Evidence,
    Patch,
    State,
    Support,
    Values,
    members,
    pack,
)
from slang.scoring import log_score
from slang.semantic import combine_values

from ._answers import AnswerCandidate, answer_candidates
from ._operations import Effect, Interpretation
from ._references import bind_writes, requests_for, subject_choices


@dataclass(frozen=True)
class Execution:
    _readings: tuple[Interpretation, ...] | Callable[[], tuple[Interpretation, ...]]
    committed: Patch = frozenset()
    answer: Values = None
    query: bool = False
    unresolved: bool = False
    candidates: tuple[AnswerCandidate, ...] = ()
    duplicate: bool = False
    published: bool = False

    @cached_property
    def readings(self) -> tuple[Interpretation, ...]:
        return self._readings() if callable(self._readings) else self._readings


def execute(
    state: State,
    readings: tuple[Interpretation, ...],
    *,
    question: bool = False,
    confidence: float = 1.0,
    observation_id: str | None = None,
) -> Execution:
    if not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Observation confidence must be in [0, 1]")
    if observation_id is not None and (
        not isinstance(observation_id, str) or not observation_id
    ):
        raise ValueError("Expected a nonempty observation ID")
    viable = [r for r in readings if r.viable]
    if not viable:
        return Execution(readings, unresolved=True)
    query = question or any(e.kind == "read" for r in readings for e in r.effects)
    if query:
        return _query(state, readings, viable, confidence)
    if not any(r.effects for r in viable):
        return Execution(readings, unresolved=len({r.expression for r in viable}) > 1)
    if observation_id is not None and observation_id in state.observation_ids:
        return Execution(readings, duplicate=True)
    with state.heap.temporary():
        result = _update(state, readings, viable, confidence)
    if observation_id is not None and (not result.unresolved or result.published):
        state.observation_ids.add(observation_id)
    return result


def _query(
    state: State,
    all_readings: tuple[Interpretation, ...],
    readings: list[Interpretation],
    confidence: float,
) -> Execution:
    requests = []
    weighted = []
    for reading in readings:
        reads = {e for e in reading.effects if e.kind == "read"}
        if len(reads) != 1:
            return Execution(all_readings, query=True)
        conditions = tuple(e for e in reading.effects if e.kind != "read")
        options = list(requests_for(state.heap, reads.pop(), conditions))
        requests.extend(options)
        weighted.append(
            (
                options,
                log_score(reading.formation.log_prior, reading.comparisons, confidence),
            )
        )
    keys = {key for key, _ in requests}
    if len({axis for _, axis in keys}) != 1:
        return Execution(all_readings, query=True)
    answer = (
        state.resolve_filtered(requests)
        if any(filters for _, filters in requests)
        else state.resolve(keys)
    )
    candidates = (
        (AnswerCandidate(answer, 0.0),)
        if answer is not None
        else answer_candidates(state, weighted)
    )
    return Execution(all_readings, query=True, answer=answer, candidates=candidates)


def _update(
    state: State,
    readings: tuple[Interpretation, ...],
    viable: list[Interpretation],
    confidence: float,
) -> Execution:
    choices = subject_choices(state.heap, viable)
    plans = []
    for r in viable:
        bindings = list(bind_writes(state.heap, r.effects, choices))
        weight = log_score(r.formation.log_prior, r.comparisons, confidence) - log(
            len(bindings)
        )
        affinities = tuple(c.affinity for c in dict.fromkeys(r.comparisons))
        evidence = Evidence(affinities, confidence)
        support = Support(weight, frozenset({evidence}))
        plans.extend((support, effects, initial) for effects, initial in bindings)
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
        start = len(branches)
        for support, effects, initial in plans:
            setup = _evaluate(state, inherited, initial, derived)
            if setup is None:
                return Execution(readings, unresolved=True)
            current = local | setup
            if not all(
                state.heap.has_attribute(e.target, e.attribute, current)
                and (
                    e.value is None
                    or state.heap.has_attribute(e.value, e.attribute, current)
                )
                for e in effects
                if e.kind == "assign"
            ):
                continue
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
            branches.append((frozenset(patch.items()), prior.combine(support)))
        if len(branches) == start:
            return Execution(readings, unresolved=True)
    if not changed:
        return Execution(readings)
    changes = state.publish_branches(branches, subjects=subjects)
    return Execution(
        readings, changes, unresolved=len({p for p, _ in branches}) > 1, published=True
    )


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
