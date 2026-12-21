"""Prepare changes to independent possibilities."""

from dataclasses import replace
from math import exp

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Confidence,
    Memory,
    Support,
    members,
)
from slang_core.scoring import agreement
from slang_core.semantic import Composition

from ._apply import apply_plan
from ._operations import Interpretation
from ._plans import prepare
from ._references import comparison, variable


def _memory_score(heap, expectations, local):
    pairs = []
    affinities = []
    for e in dict.fromkeys(expectations):
        actual = heap.read(*e.key, local)
        levels = local.get((e.target, Confidence(e.attribute)))
        if levels and levels.alternatives:
            # A later expectation may refer to a weaker proposal. Read all
            # alternatives in this branch without changing its active value.
            expected = (
                heap.lookup(e.value) if isinstance(e.value, Composition) else e.value
            )

            def agreement_with(v):
                if variable(e.value):
                    return comparison(heap, e.value, v, local) if v is not None else 0.0
                return 1.0 if expected == v else -1.0

            mass = sum(w for _, w in levels.alternatives)
            if mass:
                affinities.append(
                    sum(w * agreement_with(v) for v, w in levels.alternatives) / mass
                )
            continue
        if actual is None:
            continue
        if variable(e.value):
            values = members(actual)
            if values:
                affinities.append(
                    sum(comparison(heap, e.value, v, local) for v in values)
                    / len(values)
                )
            continue
        expected = heap.lookup(e.value) if isinstance(e.value, Composition) else e.value
        pairs.append(expected in members(actual))
    return (agreement(pairs) or 0.0) + sum(affinities) if pairs or affinities else None


def _weighted_plans(heap, plans, local, confidence):
    """Branch support tracks competing histories. Inside a branch only the
    correspondence of the selected operands qualifies the source strength.
    Counting other unrelated bindings here would dilute identical facts.
    """
    scores = []
    for plan in plans:
        gain = _memory_score(heap, plan.expectations, local)
        score = plan.support.log_weight + confidence * (gain or 0)
        scores.append((plan, score, gain is not None))
    if not scores:
        return
    unresolved = {
        target
        for option, _, _ in scores
        for target, r in option.applicability
        if r is None
    }
    total = log_sum_exp(score for _, score, _ in scores)
    masses = {}
    for option, weight, _ in scores:
        targets = {e.target for e in (*option.initial, *option.effects)}
        for target in unresolved & targets:
            masses.setdefault(target, []).append(weight)
    for plan, score, measured in scores:
        strengths = {e.target: confidence for e in (*plan.initial, *plan.effects)}
        for target, match in plan.applicability:
            if target not in strengths:
                continue
            if match is None:
                # No supplied description. Marginalize alternative values
                # for the same target rather than assuming a certain match.
                match = exp(log_sum_exp(masses[target]) - total)
            strengths[target] = min(strengths[target], confidence * match)
        yield plan, replace(plan.support, log_weight=score), measured, strengths


def updates(state: Memory, viable: list[Interpretation], confidence: float, compare):
    """Compute correlated, atomic edits without publishing partial plans."""
    plans = prepare(state, viable, confidence, compare)
    inputs = plans.inputs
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
        inherited = {
            key: state.heap.read(*key, local)
            for key in inputs
            if not isinstance(key[1], Confidence)
        }
        start = len(branches)
        for plan, support, has_gain, strengths in _weighted_plans(
            state.heap, plans.for_branch(before), local, confidence
        ):
            patch = apply_plan(state, plan, inherited, local, derived, strengths)
            if patch is None:
                continue
            applicable = True
            subjects.update(e.target for e in plan.effects)
            edits.add(frozenset(patch.items()))
            # Only pending inputs need to be published again as a correlated group.
            if len(snapshots) > 1:
                patch = dict(before) | patch
            support = prior.combine(support)
            measured |= has_gain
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
