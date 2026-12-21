"""Resolve each possible binding and declare the facts its effects read."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import log

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Attribute,
    Confidence,
    Evidence,
    Memory,
    Presence,
    Removals,
    Support,
)
from slang_core.relational import ACTIONS
from slang_core.scoring import log_score
from slang_core.semantic import Composition

from ._operations import Effect, Interpretation
from ._references import (
    bind_writes,
    describe,
    references_for,
    subject_choices,
    variable,
)


@dataclass(frozen=True)
class _Plan:
    support: Support
    effects: tuple[Effect, ...]
    initial: tuple[Effect, ...]
    expectations: tuple[Effect, ...]
    operands: frozenset
    applicability: frozenset


def _plans(
    state: Memory,
    viable: list[Interpretation],
    confidence: float,
    choices,
    local,
    compare,
) -> list[_Plan]:
    paths = defaultdict(list)
    # Bindings without comparisons describe the target only. Repeating a
    # neutral binding creates no new likelihood factor to track or replay.
    observation = state.turn + 1 if any(r.comparisons for r in viable) else 0
    heap = state.heap

    for r in viable:
        bindings = list(bind_writes(state.heap, r.effects, choices, local))
        if not bindings:
            continue
        base = r.log_prior - log(len(bindings))
        for effects, initial, mapping in bindings:
            operands = {t: a for t, a in mapping.items() if variable(t)}
            comparisons, relevance = compare(
                r,
                tuple(
                    (term, describe(heap, addr, local))
                    for term, addr in operands.items()
                ),
            )
            weight = log_score(base, tuple(comparisons), confidence)
            affinities = tuple(c.affinity for c in dict.fromkeys(comparisons))
            targets = {
                e.target: bound.target
                for e, bound in zip(r.effects, effects, strict=True)
            }
            gains = defaultdict(list)
            for c in comparisons:
                if c.left in targets:
                    gains[targets[c.left]].append(c)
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
            applicability = frozenset(
                (operands[term], match) for term, match in relevance
            )
            paths[
                effects,
                initial,
                evidence,
                expectations,
                frozenset(operands.values()),
                applicability,
            ].append((base, weight))
    plans = []
    for (
        effects,
        initial,
        evidence,
        expectations,
        operands,
        applicability,
    ), scores in paths.items():
        base = log_sum_exp(b for b, _ in scores)
        support = Support(
            log_sum_exp(w for _, w in scores),
            frozenset({replace(evidence, log_prior=base)}),
        )
        plans.append(
            _Plan(support, effects, initial, expectations, operands, applicability)
        )
    return plans


def _inputs(state, plans, dependencies, confidence):
    inputs = {
        e.key for plan in plans for e in plan.effects if not ACTIONS[e.kind].replacement
    }
    initial_keys = {e.key for plan in plans for e in plan.initial}
    inputs.update(initial_keys | dependencies)
    for plan in plans:
        for e in (*plan.initial, *plan.effects):
            action = ACTIONS[e.kind]
            if action.edits_member or action.replacement:
                key = (
                    e.target,
                    Confidence(e.attribute, e.value if action.edits_member else None),
                )
                if (
                    confidence < 1
                    or plan.operands
                    or state.heap.local(*key) is not None
                    or state.branch_inputs({key})
                ):
                    inputs.update((key, e.key))
    inputs.update(e.key for plan in plans for e in plan.expectations)
    inputs.update(
        (e.target, Confidence(e.attribute)) for plan in plans for e in plan.expectations
    )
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


def prepare(state, viable, confidence, compare):
    choices = subject_choices(state.heap, viable)
    filters = {
        key
        for refs in choices.values()
        for _, conditions in refs
        for key, _ in conditions
    }
    filters.update(
        state.description_inputs(
            {
                addr
                for term, options in choices.items()
                if variable(term)
                for addr, _ in options
            }
        )
    )
    for reading in viable:
        for expected in reading.expectations:
            if variable(expected.value):
                for _, conditions in references_for(state.heap, expected.value):
                    filters.update(key for key, _ in conditions)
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
        c: _plans(state, viable, confidence, choices, dict(c), compare)
        for c in contexts
    }
    plans = [plan for group in by_context.values() for plan in group]
    inputs = _inputs(state, plans, dependencies, confidence)
    return Plans(inputs, dependencies, by_context)
