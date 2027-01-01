"""Prepare changes to independent possibilities, one evaluated outcome at a time."""

from dataclasses import dataclass

from slang_core.common import log_sum_exp
from slang_core.memory import Memory, Patch, Support
from slang_core.relational import ResultKind

from ._apply import apply_plan
from ._concept_lookup import ConceptLookup
from ._evidence import _InputEvaluation, _InputEvidence
from ._parents import infer_parents
from ._plans import plans
from ._progress import EvaluationPhase


class Allocation:
    """A plan's conditional denominator, revised as its outcomes are evaluated."""

    def __init__(self, weight, sequence):
        self.weight = weight
        self.sequence = sequence
        self.mass = float("-inf")

    def include(self, support):
        self.mass = log_sum_exp((self.mass, support.log_weight))

    @property
    def offset(self):
        return self.weight - self.mass


@dataclass(frozen=True)
class Update:
    changes: Patch
    support: Support
    allocation: Allocation
    subjects: frozenset


def update_steps(state: Memory, viable, confidence: float, *, choices: ConceptLookup):
    """Yield correlated, atomic edits without waiting for sibling outcomes.

    Support remains unnormalized during continuation. The allocation's offset
    is applied when inspecting or publishing results, including the evidence of
    the input that generated it. Later inputs can revise that evidence normally.
    """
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
                allocation = Allocation(support.log_weight, sequence)
                for patch in apply_plan(state, plan, local):
                    for inferred in infer_parents(
                        state.heap, local, patch, search=parent_search
                    ):
                        revised = evaluation.revise(support, local | inferred)
                        allocation.include(revised)
                        yield Update(
                            frozenset(inferred.items()),
                            revised,
                            allocation,
                            frozenset(e.target for e in plan.operations),
                        )
