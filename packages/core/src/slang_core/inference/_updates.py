"""Prepare changes to independent possibilities."""

from slang_core.common import log_sum_exp
from slang_core.memory import Memory

from ._apply import apply_plan
from ._concept_lookup import ConceptLookup
from ._evidence import _InputEvaluation, _InputEvidence, distribute_support
from ._operations import Interpretation
from ._parents import infer_parents
from ._plans import plans


def update_steps(state: Memory, viable: list[Interpretation], confidence: float):
    """Compute correlated, atomic edits without publishing partial plans."""
    choices = ConceptLookup(state)
    evaluation = _InputEvaluation(state.heap)
    prefix = state.heap.facts()
    parent_search = state.parent_search()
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
            yield
            outcomes = []
            support = prior.combine(plan.support)
            for patch in apply_plan(state, plan, local):
                applicable = True
                subjects.update(e.target for e in plan.operations)
                for inferred in infer_parents(
                    state.heap, local, patch, search=parent_search
                ):
                    yield
                    revised = evaluation.revise(support, local | inferred)
                    outcomes.append((frozenset(inferred.items()), revised))
            # These are alternatives of this plan, not independent evidence.
            # Distribute its mass according to their revised semantic weights.
            if outcomes:
                scale = log_sum_exp(s.log_weight for _, s in outcomes)
                children.extend(
                    (
                        before,
                        patch,
                        distribute_support(
                            s, s.log_weight - scale + support.log_weight
                        ),
                    )
                    for patch, s in outcomes
                )
        if len(children) == start:
            children.append((before, frozenset(), prior))
    if not applicable:
        return None
    return children, subjects


def updates(state, viable, confidence):
    from slang_core.possibility import Work

    work = Work(update_steps(state, viable, confidence))
    work.run()
    return work.result
