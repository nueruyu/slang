"""Prepare changes to independent possibilities."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import log

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Attribute,
    Calculation,
    Evidence,
    Memory,
    Presence,
    Removals,
    Support,
    Values,
    members,
    pack,
)
from slang_core.relational import ACTIONS
from slang_core.scoring import agreement, log_score
from slang_core.semantic import Composition, combine_values

from ._operations import Effect, Interpretation
from ._references import bind_writes, subject_choices


@dataclass(frozen=True)
class _Plan:
    support: Support
    effects: tuple[Effect, ...]
    initial: tuple[Effect, ...]
    expectations: tuple[Effect, ...]


def _plans(
    state: Memory, viable: list[Interpretation], confidence: float, choices, local
) -> list[_Plan]:
    paths = defaultdict(list)
    # Bindings without comparisons describe the target only. Repeating a
    # neutral binding creates no new likelihood factor to track or replay.
    observation = state.turn + 1 if any(r.comparisons for r in viable) else 0
    for r in viable:
        bindings = list(bind_writes(state.heap, r.effects, choices, local))
        if not bindings:
            continue
        base = r.log_prior - log(len(bindings))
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
            expectations = tuple(
                replace(e, target=targets[e.target])
                for e in r.expectations
                if e.target in targets
            )
            paths[effects, initial, evidence, expectations].append((base, weight))
    plans = []
    for (effects, initial, evidence, expectations), scores in paths.items():
        base = log_sum_exp(b for b, _ in scores)
        support = Support(
            log_sum_exp(w for _, w in scores),
            frozenset({replace(evidence, log_prior=base)}),
        )
        plans.append(_Plan(support, effects, initial, expectations))
    return plans


def _inputs(state, plans, dependencies):
    inputs = {
        e.key for plan in plans for e in plan.effects if not ACTIONS[e.kind].replacement
    }
    initial_keys = {e.key for plan in plans for e in plan.initial}
    inputs.update(initial_keys | dependencies)
    inputs.update(e.key for plan in plans for e in plan.expectations)
    tracked = {
        (e.target, Removals(e.attribute))
        for plan in plans
        for e in (*plan.effects, *plan.initial)
        if ACTIONS[e.kind].member is not None
    }
    inputs.update(state.branch_inputs(tracked))
    # Replacement reads existence on both ends. Include only uncertain
    # attributes that have no unconditional declaration in static knowledge.
    required = {
        (ref, e.attribute)
        for plan in plans
        for e in plan.effects
        if ACTIONS[e.kind].replacement
        for ref in (e.target, e.value)
        if ref is not None and not state.heap.declares(ref, e.attribute)
    }
    inputs.update(state.branch_inputs(required) | state.inherited_inputs(required))
    return inputs, initial_keys


def _try_plan(state, plan, inherited, local, derived):
    setup = _evaluate(state, inherited, plan.initial, derived, initialize=True)
    if setup is None:
        return None
    current = local | setup
    for e in plan.effects:
        if ACTIONS[e.kind].replacement:
            for address in (e.target, e.value):
                if address is not None and not state.heap.has_attribute(
                    address, e.attribute, current
                ):
                    return None
    writes = _evaluate(state, inherited | setup, plan.effects, derived)
    if writes is None:
        return None
    patch = setup | writes
    for edge in plan.initial:
        patch[edge.target, Presence()] = edge.target
    for key, value in patch.items():
        if value == frozenset() and state.heap.read(*key, local | {key: None}) is None:
            patch[key] = None
    return patch


def _memory_score(heap, expectations, local):
    pairs = []
    for e in dict.fromkeys(expectations):
        actual = heap.read(*e.key, local)
        if actual is None:
            continue
        expected = heap.lookup(e.value) if isinstance(e.value, Composition) else e.value
        pairs.append(expected in members(actual))
    return agreement(pairs)


def updates(state: Memory, viable: list[Interpretation], confidence: float):
    """Compute correlated, atomic edits without publishing partial plans."""
    choices = subject_choices(state.heap, viable)
    filters = {
        key
        for refs in choices.values()
        for _, conditions in refs
        for key, _ in conditions
    }
    for reading in viable:
        for e in reading.effects:
            if (
                isinstance(e.value, Composition)
                and (ref := state.heap.lookup(e.value)) in state.heap.conditional
            ):
                filters.add((ref, Presence()))
    dependencies = state.branch_inputs(filters) | state.inherited_inputs(filters)

    # Plan each distinct binding context only once, before evaluating writes.
    def context(patch):
        return frozenset((key, value) for key, value in patch if key in dependencies)

    contexts = {context(p) for p in state.snapshots(dependencies)}
    by_context = {
        c: _plans(state, viable, confidence, choices, dict(c)) for c in contexts
    }
    plans = [plan for group in by_context.values() for plan in group]
    inputs, initial_keys = _inputs(state, plans, dependencies)
    snapshots = state.snapshots(
        inputs | state.inherited_inputs(inputs), correlated=True
    )
    derived = {}
    branches = []
    subjects = set()
    edits = set()
    applicable = False
    measured = False
    for before, prior in snapshots.items():
        local = dict(before)
        inherited = {key: state.heap.read(*key, local) for key in inputs}
        for key in initial_keys:
            inherited[key] = state.heap.initial_values(*key, local)
        start = len(branches)
        for plan in by_context[context(before)]:
            patch = _try_plan(state, plan, inherited, local, derived)
            if patch is None:
                continue
            applicable = True
            subjects.update(e.target for e in plan.effects)
            edits.add(frozenset(patch.items()))
            # Only pending inputs need to be published again as a correlated group.
            if len(snapshots) > 1:
                patch = dict(before) | patch
            support = prior.combine(plan.support)
            gain = _memory_score(state.heap, plan.expectations, local)
            if gain is not None:
                measured = True
                support = replace(
                    support, log_weight=support.log_weight + confidence * gain
                )
            branches.append((frozenset(patch.items()), support))
        if len(branches) == start:
            # A branch with no admissible change keeps its previous facts.
            branches.append((before, prior))
            edits.add(frozenset())
    if not applicable:
        return None
    if not any(edits):
        return [], subjects
    if len(edits) == 1 and not measured:
        branches = [(edits.pop(), Support())]
    return branches, subjects


def _evaluate(
    state: Memory,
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
