"""Prepare changes to independent possibilities."""

from dataclasses import replace
from math import fsum

from slang_core.memory import Memory, members
from slang_core.semantic import TurnProjections

from ._apply import apply_plan
from ._operations import Interpretation
from ._parents import infer_parents
from ._plans import plans
from ._references import SubjectChoices, remembered_fit


def _memory_score(heap, expectations, local):
    """Compare requested values with the current members of this branch."""
    if not expectations:
        return None
    projections = TurnProjections(heap.space)
    scores = []
    for e in dict.fromkeys(expectations):
        expected = e.value
        if expected is None:
            continue
        fits = (
            remembered_fit(projections, heap, expected, value, local)
            for value in members(heap.read(*e.key, local))
        )
        best = max((fit.contribution for fit in fits if fit is not None), default=None)
        if best is not None:
            scores.append(best)
    return fsum(scores) if scores else None


def updates(state: Memory, viable: list[Interpretation], confidence: float):
    """Compute correlated, atomic edits without publishing partial plans."""
    choices = SubjectChoices(state)
    children = []
    subjects = set()
    applicable = False
    for before, prior in state.parents():
        local = dict(before)
        start = len(children)
        for plan in plans(state, viable, confidence, choices, local):
            for patch in apply_plan(state, plan, local):
                applicable = True
                subjects.update(e.target for e in plan.operations)
                support = prior.combine(plan.support)
                gain = _memory_score(state.heap, plan.expectations, local)
                if gain is not None:
                    support = replace(
                        support, log_weight=support.log_weight + confidence * gain
                    )
                for inferred, gain in infer_parents(
                    state.heap, local, patch, confidence
                ):
                    children.append(
                        (
                            before,
                            frozenset(inferred.items()),
                            replace(support, log_weight=support.log_weight + gain),
                        )
                    )
        if len(children) == start:
            children.append((before, frozenset(), prior))
    if not applicable:
        return None
    if len(children) == 1 and not children[0][1]:
        return [], subjects
    return children, subjects
