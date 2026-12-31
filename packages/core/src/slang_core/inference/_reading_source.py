"""Prepare caller-supplied interpretations at the relation-stage boundary."""

from ._operands import prepare_interpretations
from ._source import ObservationSource


class ReadingSource(ObservationSource):
    def __init__(self, memory, readings):
        self.memory = memory
        self.readings = tuple(readings)
        self._prepared = None

    def prepare(self):
        if self._prepared is None:
            _introduce(self.memory, self.readings)
            self._prepared = prepare_interpretations(self.readings, self.memory)
            yield

    def interpretations(self):
        if self._prepared is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return iter(self._prepared)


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
