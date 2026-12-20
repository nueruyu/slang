"""Prepare changes to independent possibilities."""

from dataclasses import replace

from slang_core.memory import (
    Memory,
    Support,
    members,
)
from slang_core.scoring import agreement
from slang_core.semantic import Composition, Reference

from ._apply import apply_plan
from ._operations import Interpretation
from ._plans import prepare
from ._references import references_for


def _memory_score(heap, expectations, local):
    pairs = []
    for e in dict.fromkeys(expectations):
        actual = heap.read(*e.key, local)
        if actual is None:
            continue
        if isinstance(e.value, Reference):
            pairs.append(
                any(
                    candidate in members(actual) and heap.matches_all(filters, local)
                    for candidate, filters in references_for(heap, e.value)
                )
            )
            continue
        expected = heap.lookup(e.value) if isinstance(e.value, Composition) else e.value
        pairs.append(expected in members(actual))
    return agreement(pairs)


def updates(state: Memory, viable: list[Interpretation], confidence: float):
    """Compute correlated, atomic edits without publishing partial plans."""
    plans = prepare(state, viable, confidence)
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
        inherited = {key: state.heap.read(*key, local) for key in inputs}
        start = len(branches)
        for plan in plans.for_branch(before):
            patch = apply_plan(state, plan, inherited, local, derived)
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
