"""Prepare changes to independent possibilities."""

from slang_core.memory import Memory

from ._apply import apply_plan
from ._evidence import _InputEvaluation, _InputEvidence
from ._operations import Interpretation
from ._parents import infer_parents
from ._plans import plans
from ._references import SubjectChoices


def updates(state: Memory, viable: list[Interpretation], confidence: float):
    """Compute correlated, atomic edits without publishing partial plans."""
    choices = SubjectChoices(state)
    evaluation = _InputEvaluation(state.heap)
    prefix = state.heap.facts()
    children = []
    subjects = set()
    applicable = False
    for before, prior in state.parents():
        local = dict(before)
        start = len(children)
        sequence = 1 + max(
            (e.sequence for e in prior.evidence if isinstance(e, _InputEvidence)),
            default=0,
        )
        for plan in plans(state, viable, confidence, choices, local, prefix, sequence):
            for patch in apply_plan(state, plan, local):
                applicable = True
                subjects.update(e.target for e in plan.operations)
                support = prior.combine(plan.support)
                for inferred in infer_parents(state.heap, local, patch):
                    children.append(
                        (
                            before,
                            frozenset(inferred.items()),
                            evaluation.revise(support, local | inferred),
                        )
                    )
        if len(children) == start:
            children.append((before, frozenset(), prior))
    if not applicable:
        return None
    return children, subjects
