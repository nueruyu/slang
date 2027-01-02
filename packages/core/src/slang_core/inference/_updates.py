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


class WorldUpdates:
    """Evaluate interpretations against one world's unchanged input prefix."""

    def __init__(self, state, confidence, *, choices, parent_search=ParentSearch):
        self.state = state
        self.confidence = confidence
        self.choices = choices
        self.evaluation = _InputEvaluation(state.heap)
        self.prefix = state.heap.facts()
        self._parent_search = parent_search
        self._definitions = None
        self._parents = None

    def apply(self, reading):
        yield
        if not reading.viable or reading.result_kind in {
            ResultKind.QUERY,
            ResultKind.VERIFY,
        }:
            return
        state = self.state
        if state.heap.space is not self._definitions:
            self._definitions = state.heap.space
            self._parents = self._parent_search(state.heap.space, state.heap.introduced)
        for before, prior in state.parents():
            local = dict(before)
            sequence = 1 + max(
                (e.sequence for e in prior.evidence if isinstance(e, _InputEvidence)),
                default=0,
            )
            for plan in plans(
                state,
                [reading],
                self.confidence,
                self.choices,
                local,
                self.prefix,
                sequence,
            ):
                yield
                support = prior.combine(plan.support)
                for patch in apply_plan(state, plan, local):
                    for inferred in infer_parents(
                        state.heap, local, patch, search=self._parents
                    ):
                        revised = self.evaluation.revise(support, local | inferred)
                        yield Update(
                            frozenset(inferred.items()),
                            revised,
                            frozenset(e.target for e in plan.operations),
                        )


def update_steps(state: Memory, viable, confidence: float, *, choices: ConceptLookup):
    """Evaluate a stream with the same lifetime as incremental world updates."""
    updates = WorldUpdates(state, confidence, choices=choices)
    for reading in viable:
        if isinstance(reading, InferencePhase):
            yield reading
        else:
            yield from updates.apply(reading)
