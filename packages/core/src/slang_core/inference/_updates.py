"""Prepare changes to independent possibilities, one evaluated outcome at a time."""

from dataclasses import dataclass

from slang_core.inference._apply import apply_plan
from slang_core.inference._concept_lookup import ConceptLookup
from slang_core.inference._evidence import _InputEvaluation, _InputEvidence
from slang_core.inference._parents import ParentSearch, infer_parents
from slang_core.inference._plans import plans
from slang_core.inference._progress import InferencePhase
from slang_core.models.memory import Memory, Patch, Support
from slang_core.models.relational import ResultKind


@dataclass(frozen=True)
class Update:
    changes: Patch
    support: Support
    subjects: frozenset


def update_steps(
    state: Memory,
    viable,
    confidence: float,
    *,
    choices: ConceptLookup,
    parent_search=None,
):
    """Yield independent outcomes with their raw evaluated support."""
    evaluation = _InputEvaluation(state.heap)
    prefix = state.heap.facts()
    if parent_search is None:
        parent_search = ParentSearch(state.heap.space, state.heap.introduced)
    for reading in viable:
        if isinstance(reading, InferencePhase):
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
