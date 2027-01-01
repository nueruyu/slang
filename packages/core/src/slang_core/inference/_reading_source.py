"""Prepare caller-supplied interpretations at the relation-stage boundary."""

from dataclasses import replace

from slang_core.memory import OwnershipContext
from slang_core.possibility import Alternatives

from ._interpretation import PreparedInterpretation
from ._operands import OperandWeights, unweighted_interpretations
from ._progress import EvaluationPhase
from ._source import ObservationSource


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
        return (r for r in self._prepared if not isinstance(r, EvaluationPhase))

    def interpretation_steps(self):
        if self._prepared is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return iter(self._prepared)

    def _interpret(self):
        fixed = tuple(r for r in self.readings if isinstance(r, PreparedInterpretation))
        yield from fixed
        pending = tuple(
            r for r in self.readings if not isinstance(r, PreparedInterpretation)
        )
        if not pending:
            return
        for patch in self.memory.ownership_contexts():
            local = dict(patch)
            bases = tuple(
                replace(
                    r,
                    requirements=tuple(
                        req.in_world(self.memory.heap, local) for req in r.requirements
                    ),
                )
                for r in unweighted_interpretations(pending)
            )
            weights = OperandWeights(
                bases,
                self.memory.heap.space_for(local),
                heap=self.memory.heap,
                local=local,
            )
            yield EvaluationPhase.RELATION
            for reading in bases:
                for row in weights.weigh_steps(reading):
                    if row is None:
                        yield EvaluationPhase.RELATION
                    else:
                        yield EvaluationPhase.SEMANTIC
                        yield PreparedInterpretation.prepare(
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
