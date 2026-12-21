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
from slang_core.scoring import Comparison, log_score
from slang_core.semantic import Composition, TurnProjections

from ._operations import Effect, Interpretation
from ._references import (
    bind_writes,
    comparison,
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


def _plans(
    state: Memory, viable: list[Interpretation], confidence: float, choices, local
) -> list[_Plan]:
    paths = defaultdict(list)
    # Bindings without comparisons describe the target only. Repeating a
    # neutral binding creates no new likelihood factor to track or replay.
    observation = state.turn + 1 if any(r.comparisons for r in viable) else 0
    heap = state.heap
    projections = TurnProjections(heap.space)
    for r in viable:
        bindings = list(bind_writes(state.heap, r.effects, choices, local))
        if not bindings:
            continue
        base = r.log_prior - log(len(bindings))
        for effects, initial, mapping in bindings:
            operands = {t: a for t, a in mapping.items() if variable(t)}
            comparisons = []
            for c in r.comparisons:
                if c.right in operands:
                    addr = operands[c.right]
                    value = describe(
                        heap, addr, local, {e.attribute for e in c.right.changes}
                    )
                    comparisons.extend(
                        Comparison.connection(
                            projections,
                            c.left,
                            value,
                            ((c.axis, c.importance),) if c.axis else (),
                        )
                    )
                else:
                    comparisons.append(c)
            for term, addr in operands.items():
                if term.labels or term.changes:
                    comparisons.append(
                        Comparison(
                            term, addr, None, comparison(heap, term, addr, local)
                        )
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
            paths[
                effects, initial, evidence, expectations, frozenset(operands.values())
            ].append((base, weight))
    plans = []
    for (effects, initial, evidence, expectations, operands), scores in paths.items():
        base = log_sum_exp(b for b, _ in scores)
        support = Support(
            log_sum_exp(w for _, w in scores),
            frozenset({replace(evidence, log_prior=base)}),
        )
        plans.append(_Plan(support, effects, initial, expectations, operands))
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
            key = (
                e.target,
                Confidence(e.attribute, e.value if action.edits_member else None),
            )
            if (
                confidence < 1
                or state.heap.local(*key) is not None
                or state.branch_inputs({key})
            ):
                inputs.update((key, e.key))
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
    choices = subject_choices(state.heap, viable)
    filters = {
        key
        for refs in choices.values()
        for _, conditions in refs
        for key, _ in conditions
    }
    for term, options in choices.items():
        if variable(term):
            for address, _ in options:
                for change in term.changes:
                    filters.add((address, change.attribute))
                    filters.add((address, Removals(change.attribute)))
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
        c: _plans(state, viable, confidence, choices, dict(c)) for c in contexts
    }
    plans = [plan for group in by_context.values() for plan in group]
    inputs = _inputs(state, plans, dependencies, confidence)
    return Plans(inputs, dependencies, by_context)
