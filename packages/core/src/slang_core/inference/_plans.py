"""Resolve each possible binding and declare the facts its effects read."""

from collections import defaultdict
from dataclasses import dataclass, replace

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Attribute,
    Evidence,
    Memory,
    Presence,
    Removals,
    Support,
    members,
)
from slang_core.relational import ACTIONS
from slang_core.scoring import log_score
from slang_core.semantic import Composition

from ._operations import Effect, Interpretation
from ._references import SubjectChoices, attribute_inputs, bind_writes


@dataclass(frozen=True)
class _Plan:
    support: Support
    effects: tuple[Effect, ...]
    initial: tuple[Effect, ...]
    expectations: tuple[Effect, ...]
    fresh: frozenset[int]


def _plans(
    state: Memory, viable: list[Interpretation], confidence: float, choices, local
) -> list[_Plan]:
    paths = defaultdict(list)
    for r in viable:
        bindings = bind_writes(state, r.effects, choices, local)
        affinities = tuple(c.affinity for c in dict.fromkeys(r.comparisons))
        for effects, targets, initial, fresh, log_mass in bindings:
            base = r.log_prior + log_mass
            weight = log_score(base, r.comparisons, confidence)
            gains = defaultdict(list)
            for comparison in r.comparisons:
                if comparison.left in targets:
                    gains[targets[comparison.left]].append(comparison)
            evidence = Evidence(
                affinities,
                confidence,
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
            paths[effects, initial, evidence, expectations, fresh].append(
                (base, weight)
            )
    plans = []
    for (effects, initial, evidence, expectations, fresh), scores in paths.items():
        base = log_sum_exp(b for b, _ in scores)
        support = Support(
            log_sum_exp(w for _, w in scores),
            frozenset({replace(evidence, log_prior=base)}),
        )
        plans.append(_Plan(support, effects, initial, expectations, fresh))
    return plans


def _inputs(state, plans, dependencies):
    inputs = {
        e.key for plan in plans for e in plan.effects if not ACTIONS[e.kind].replacement
    }
    initial_keys = {e.key for plan in plans for e in plan.initial}
    inputs.update(initial_keys | dependencies)
    # An expectation compares the value itself, including its current attributes.
    expected_keys = {e.key for plan in plans for e in plan.expectations}
    inputs.update(expected_keys)
    inputs.update(
        attribute_inputs(
            state,
            {
                e.value
                for plan in plans
                for e in plan.expectations
                if isinstance(e.value, int)
            },
        )
    )
    for key in expected_keys:
        keys = {key} | state.inherited_inputs({key})
        values = {
            value
            for patch in state.snapshots(keys)
            for value in members(state.heap.read(*key, dict(patch)))
        }
        inputs.update(attribute_inputs(state, values))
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
    return inputs


@dataclass(frozen=True)
class Plans:
    inputs: set[Attribute]
    dependencies: set[Attribute]
    by_context: dict

    def for_branch(self, patch):
        return self.by_context[_context(patch, self.dependencies)]


def _context(patch, dependencies):
    return frozenset((key, value) for key, value in patch if key in dependencies)


def prepare(state, viable, confidence):
    choices = SubjectChoices(state, viable)
    filters = choices.dependencies(state)
    for reading in viable:
        for e in reading.effects:
            ref = (
                state.heap.lookup(e.value)
                if isinstance(e.value, Composition)
                else e.value
            )
            if ref in state.heap.conditional:
                filters.add((ref, Presence()))
    dependencies = state.branch_inputs(filters) | state.inherited_inputs(filters)

    # Plan each distinct binding context only once, before evaluating writes.
    contexts = state.snapshots(dependencies)
    by_context = {
        c: _plans(state, viable, confidence, choices, dict(c)) for c in contexts
    }
    plans = [plan for group in by_context.values() for plan in group]
    inputs = _inputs(state, plans, dependencies)
    return Plans(inputs, dependencies, by_context)
