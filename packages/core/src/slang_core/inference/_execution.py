"""Evaluate candidate effects against a single pre-turn snapshot."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from math import isfinite, log

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Attribute,
    Calculation,
    Evidence,
    Patch,
    Removals,
    State,
    Support,
    Values,
    members,
    pack,
)
from slang_core.relational import ACTIONS, ResultKind
from slang_core.scoring import log_score
from slang_core.semantic import combine_values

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
    verification: tuple[float, ...] = ()
    proposed: tuple[tuple[Effect, ...], ...] = ()

    @cached_property
    def readings(self) -> tuple[Interpretation, ...]:
        return self._readings() if callable(self._readings) else self._readings


def execute(
    state: State,
    readings: tuple[Interpretation, ...],
    *,
    verify: frozenset[str] = frozenset(),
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

    groups = defaultdict(list)
    for reading in viable:
        kind = reading.result_kind
        if (
            kind is ResultKind.STATEMENT
            and reading.formation.source.concept.id in verify
        ):
            kind = ResultKind.VERIFY
        groups[kind].append(reading)
    queries = groups[ResultKind.QUERY]
    checks = groups[ResultKind.VERIFY]
    statements = groups[ResultKind.STATEMENT]
    if queries or checks:
        result = _query(state, readings, queries, confidence)
        if checks or statements:
            return replace(
                result,
                proposed=tuple(r.effects for r in checks + statements),
                answer=None,
                verification=tuple(_verify(state, r.effects) for r in checks),
            )
        return result
    if not statements:
        return Execution(readings, unresolved=len({r.expression for r in viable}) > 1)
    if observation_id is not None and observation_id in state.observation_ids:
        return Execution(readings, duplicate=True)
    with state.heap.temporary():
        result = _update(state, readings, statements, confidence)
    if observation_id is not None and (not result.unresolved or result.published):
        state.observation_ids.add(observation_id)
    return result


def _verify(state: State, effects: tuple[Effect, ...]) -> float:
    """Mass of histories witnessing every requested predicate, without writing."""
    groups = []
    keys = set()
    for target in dict.fromkeys(e.target for e in effects):
        conditions = tuple(e for e in effects if e.target == target)
        options = [
            filters
            for _, filters in requests_for(state.heap, conditions[0], conditions)
        ]
        keys.update(key for filters in options for key, _ in filters)
        groups.append(options)
    total = 0.0
    for patch, support in state.snapshots(keys | state.inherited_inputs(keys)).items():
        local = dict(patch)
        if all(
            any(state.heap.matches_all(filters, local) for filters in options)
            for options in groups
        ):
            total += support.weight
    return total


def _query(
    state: State,
    all_readings: tuple[Interpretation, ...],
    readings: list[Interpretation],
    confidence: float,
) -> Execution:
    by_axis = defaultdict(list)
    multiple = False
    for reading in readings:
        reads = tuple(dict.fromkeys(e for e in reading.effects if e.kind == "read"))
        conditions = tuple(e for e in reading.effects if e.kind != "read")
        weight = log_score(
            reading.formation.log_prior, reading.comparisons, confidence
        ) - log(len(reads))
        multiple |= len(reads) > 1
        for read in reads:
            options = list(requests_for(state.heap, read, conditions))
            by_axis[read.attribute].append((options, weight))
    if not by_axis:
        return Execution(all_readings, query=True)
    masses = {axis: log_sum_exp(w for _, w in rows) for axis, rows in by_axis.items()}
    scale = log_sum_exp(masses.values())
    candidates = []
    answer = None
    for axis, weighted in by_axis.items():
        requests = [request for options, _ in weighted for request in options]
        keys = {key for key, _ in requests}
        agreed = (
            state.resolve_filtered(requests)
            if any(filters for _, filters in requests)
            else state.resolve(keys)
        )
        if not multiple and len(by_axis) == 1:
            answer = agreed
        options = (
            (AnswerCandidate(agreed, 0.0),)
            if agreed is not None
            else answer_candidates(state, weighted)
        )
        candidates.extend(
            replace(c, attribute=axis, log_weight=c.log_weight + masses[axis] - scale)
            for c in options
        )
    return Execution(
        all_readings, query=True, answer=answer, candidates=tuple(candidates)
    )


@dataclass(frozen=True)
class _Plan:
    support: Support
    effects: tuple[Effect, ...]
    initial: tuple[Effect, ...]


def _plans(
    state: State, viable: list[Interpretation], confidence: float, choices, local
) -> list[_Plan]:
    paths = defaultdict(list)
    # Bindings without comparisons describe the target only. Repeating a
    # neutral binding creates no new likelihood factor to track or replay.
    observation = state.turn + 1 if any(r.comparisons for r in viable) else 0
    for r in viable:
        bindings = list(bind_writes(state.heap, r.effects, choices, local))
        if not bindings:
            continue
        base = r.formation.log_prior - log(len(bindings))
        weight = log_score(base, r.comparisons, confidence)
        affinities = tuple(c.affinity for c in dict.fromkeys(r.comparisons))
        for effects, initial in bindings:
            targets = {
                e.target: bound.target
                for e, bound in zip(r.effects, effects, strict=True)
            }
            gains = defaultdict(list)
            for comparison in r.comparisons:
                if comparison.left in targets:
                    gains[targets[comparison.left]].append(comparison)
            evidence = Evidence(
                affinities,
                confidence,
                observation,
                frozenset(
                    (t, log_score(0.0, tuple(gains[t]), confidence))
                    for t in targets.values()
                ),
            )
            paths[effects, initial, evidence].append((base, weight))
    plans = []
    for (effects, initial, evidence), scores in paths.items():
        base = log_sum_exp(b for b, _ in scores)
        support = Support(
            log_sum_exp(w for _, w in scores),
            frozenset({replace(evidence, log_prior=base)}),
        )
        plans.append(_Plan(support, effects, initial))
    return plans


def _update(
    state: State,
    readings: tuple[Interpretation, ...],
    viable: list[Interpretation],
    confidence: float,
) -> Execution:
    choices = subject_choices(state.heap, viable)
    filters = {
        key
        for refs in choices.values()
        for _, conditions in refs
        for key, _ in conditions
    }
    dependencies = state.pending_inputs(filters) | state.inherited_inputs(filters)

    # Plan each distinct binding context only once, before evaluating writes.
    def context(patch):
        return frozenset((key, value) for key, value in patch if key in dependencies)

    contexts = {context(p) for p in state.snapshots(dependencies)}
    by_context = {
        c: _plans(state, viable, confidence, choices, dict(c)) for c in contexts
    }
    plans = [plan for group in by_context.values() for plan in group]
    inputs = {
        e.key for plan in plans for e in plan.effects if not ACTIONS[e.kind].replacement
    }
    initial_keys = {e.key for plan in plans for e in plan.initial}
    inputs.update(initial_keys | dependencies)
    tracked = {
        (e.target, Removals(e.attribute))
        for plan in plans
        for e in (*plan.effects, *plan.initial)
        if ACTIONS[e.kind].member is not None
    }
    inputs.update(state.pending_inputs(tracked))
    snapshots = state.snapshots(
        inputs | state.inherited_inputs(inputs), correlated=True
    )
    derived = {}
    branches = []
    subjects = set()
    edits = set()
    for before, prior in snapshots.items():
        local = dict(before)
        inherited = {key: state.heap.read(*key, local) for key in inputs}
        for key in initial_keys:
            inherited[key] = state.heap.initial_values(*key, local)
        start = len(branches)
        for plan in by_context[context(before)]:
            effects = plan.effects
            setup = _evaluate(state, inherited, plan.initial, derived, initialize=True)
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
                if ACTIONS[e.kind].replacement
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
            edits.add(frozenset(patch.items()))
            # Only pending inputs need to be published again as a correlated group.
            if len(snapshots) > 1:
                patch = dict(before) | patch
            branches.append((frozenset(patch.items()), prior.combine(plan.support)))
        if len(branches) == start:
            return Execution(readings, unresolved=True)
    if not any(edits):
        return Execution(readings)
    # Identical edits need no history rewrite. Keep unrelated support intact.
    if len(edits) == 1:
        branches = [(edits.pop(), Support())]
    changes = state.publish_branches(branches, subjects=subjects)
    state.turn += 1
    return Execution(
        readings,
        frozenset((k, v) for k, v in changes if not isinstance(k[1], Removals)),
        unresolved=len({p for p, _ in branches}) > 1,
        published=True,
    )


def _evaluate(
    state: State,
    before: dict[Attribute, Values],
    effects: tuple[Effect, ...],
    derived: dict,
    *,
    initialize: bool = False,
) -> dict[Attribute, Values] | None:
    patch: dict[Attribute, Values] = {}
    heap = state.heap
    for effect in effects:
        key = effect.key
        history = effect.target, Removals(effect.attribute)
        previous = members(
            patch.get(history, before.get(history, heap.local(*history)))
        )
        action = ACTIONS[effect.kind]
        if action.replacement:
            if previous:
                patch[history] = None
            patch[key] = effect.value if effect.value is not None else frozenset()
            continue
        current = before[key]
        if action.edits_member:
            if effect.value is None:
                return None
            values = members(patch.get(key, current))
            updated = (
                values | {effect.value}
                if effect.kind == "include"
                else values - {effect.value}
            )
            removed = (
                previous | {effect.value}
                if effect.kind == "remove"
                else previous - {effect.value}
            )
            if removed != previous:
                patch[history] = pack(removed)
            if updated != values or initialize:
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
            derived[operation] = heap.allocate(
                value, calculation=Calculation(effect.kind, effect.value)
            )
        patch[key] = derived[operation]
    return patch
