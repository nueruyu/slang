"""Prepare changes to independent possibilities, one evaluated outcome at a time."""

from dataclasses import dataclass

from slang_core.memory import Memory, Patch, Support
from slang_core.relational import ResultKind

from ._apply import apply_plan
from ._concept_lookup import ConceptLookup
from ._evidence import _InputEvaluation, _InputEvidence
from ._parents import infer_parents
from ._plans import plans
from ._progress import EvaluationPhase


@dataclass(frozen=True)
class Update:
    changes: Patch
    support: Support
    subjects: frozenset


def update_steps(state: Memory, viable, confidence: float, *, choices: ConceptLookup):
    """Yield independent outcomes with their raw evaluated support."""
    evaluation = _InputEvaluation(state.heap)
    prefix = state.heap.facts()
    parent_search = state.parent_search()
    for reading in viable:
        if isinstance(reading, EvaluationPhase):
            yield reading
            continue
        yield
        if not reading.viable or reading.result_kind in {
            ResultKind.QUERY,
            ResultKind.VERIFY,
        }:
            continue
        for before, prior in state.parents():
            local = dict(before)
            sequence = 1 + max(
                (e.sequence for e in prior.evidence if isinstance(e, _InputEvidence)),
                default=0,
            )
            for plan in plans(
                state, [reading], confidence, choices, local, prefix, sequence
            ):
                yield
                support = prior.combine(plan.support)
                for patch in apply_plan(state, plan, local):
                    for inferred in infer_parents(
                        state.heap, local, patch, search=parent_search
                    ):
                        revised = evaluation.revise(support, local | inferred)
                        yield Update(
                            frozenset(inferred.items()),
                            revised,
                            frozenset(e.target for e in plan.operations),
                        )
