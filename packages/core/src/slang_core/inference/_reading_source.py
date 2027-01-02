"""Prepare caller-supplied interpretations at the relation-stage boundary."""

from slang_core.inference._concept_recognition import (
    ConceptRecognition,
    unweighted_interpretations,
)
from slang_core.inference._progress import InferencePhase
from slang_core.inference.ports._input import ObservationSource
from slang_core.models.memory import OwnershipContext
from slang_core.models.possibility import Alternatives
from slang_core.models.possibility._interpretation import EvaluatedInterpretation


class ReadingSource(ObservationSource):
    def __init__(self, memory, readings):
        self.memory = memory
        self.readings = tuple(readings)
        self._prepared = None

    def prepare_input(self):
        _introduce(self.memory, self.readings)
        yield

    def in_memory(self, memory):
        return ReadingSource(memory, self.readings)

    def context_key(self, memory):
        return frozenset(memory.ownership_contexts())

    def prepare(self):
        if self._prepared is None:
            yield from self.prepare_input()
            self._prepared = Alternatives(self._interpret())

    def interpretations(self):
        if self._prepared is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return (r for r in self._prepared if not isinstance(r, InferencePhase))

    def interpretation_steps(self):
        if self._prepared is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return iter(self._prepared)

    def _interpret(self):
        fixed = tuple(
            r for r in self.readings if isinstance(r, EvaluatedInterpretation)
        )
        yield from fixed
        pending = tuple(
            r for r in self.readings if not isinstance(r, EvaluatedInterpretation)
        )
        if not pending:
            return
        for patch in self.memory.ownership_contexts():
            local = dict(patch)
            bases = unweighted_interpretations(pending)
            weights = ConceptRecognition(
                bases,
                self.memory.heap.space_for(local),
                heap=self.memory.heap,
                local=local,
            )
            yield InferencePhase.RELATION
            for reading in bases:
                for row in weights.weigh_steps(reading):
                    if row is None:
                        yield InferencePhase.RELATION
                    else:
                        yield InferencePhase.SEMANTIC
                        yield EvaluatedInterpretation.prepare(
                            row, OwnershipContext(patch)
                        )


def _introduce(state, readings):
    # Formations carry newly introduced definitions across the public handoff.
    # Register vocabulary only; this must not publish branch-local facts.
    pending = [r.formation for r in readings if r.formation is not None]
    introduced = set()
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.source.novel:
            introduced.add(node.source.concept.id)
        pending.extend(c for c in node.arguments if c is not None)
    state.heap.introduce(introduced)
