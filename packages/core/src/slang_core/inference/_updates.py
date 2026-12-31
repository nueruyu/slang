"""Prepare changes to independent possibilities."""

from slang_core.common import log_sum_exp
from slang_core.memory import Memory
from slang_core.possibility import Alternatives
from slang_core.relational import ResultKind

from ._apply import apply_plan
from ._concept_lookup import ConceptLookup
from ._evidence import _InputEvaluation, _InputEvidence, distribute_support
from ._operands import prepare_interpretations
from ._parents import infer_parents
from ._plans import plans


def update_steps(state: Memory, viable, confidence: float, *, completed=None):
    """Compute correlated, atomic edits without publishing partial plans."""
    choices = ConceptLookup(state)
    evaluation = _InputEvaluation(state.heap)
    prefix = state.heap.facts()
    parent_search = state.parent_search()
    children = [] if completed is None else completed
    subjects = set()
    applicable = False
    parents = Alternatives(state.parents())
    changed = set()
    for reading in viable:
        yield
        if not reading.viable or reading.result_kind in {
            ResultKind.QUERY,
            ResultKind.VERIFY,
        }:
            continue
        for index, (before, prior) in enumerate(parents):
            local = dict(before)
            sequence = 1 + max(
                (e.sequence for e in prior.evidence if isinstance(e, _InputEvidence)),
                default=0,
            )
            for plan in plans(
                state, [reading], confidence, choices, local, prefix, sequence
            ):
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
                # Normalize only this plan's numeric alternatives. Other readings
                # and parent worlds retain their independent, unnormalized mass.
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
                    changed.add(index)
                    yield
    if applicable:
        for index, (before, prior) in enumerate(parents):
            if index not in changed:
                children.append((before, frozenset(), prior))
    if not applicable:
        return None
    order = {id(before): index for index, (before, _) in enumerate(parents.evaluated)}
    children.sort(key=lambda row: order[id(row[0])])
    return children, subjects


def updates(state, viable, confidence):
    from slang_core.possibility import Work

    work = Work(update_steps(state, prepare_interpretations(viable, state), confidence))
    work.run()
    return work.result
