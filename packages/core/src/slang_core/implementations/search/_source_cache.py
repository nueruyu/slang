"""Shared input preparation and interpretation streams for equivalent ownership."""

from slang_core.inference._progress import InferencePhase
from slang_core.inference._source import InterpretationStream
from slang_core.models.possibility._interpretation import EvaluatedInterpretation


class SourceCache(InterpretationStream):
    def __init__(self, source):
        self.source = source
        self.ready = False
        self._prepare = iter(source.prepare())
        self.items = []
        self._stream = None
        self.complete = False

    @property
    def log_weight(self):
        return self.source.log_weight

    def prepare_steps(self):
        while not self.ready:
            yield InferencePhase.RELATION
            try:
                next(self._prepare)
            except StopIteration:
                self.ready = True

    @property
    def readings(self):
        """Replay results, never the work markers used to obtain them."""
        index = 0
        while True:
            if index < len(self.items):
                yield self.items[index]
                index += 1
                continue
            if self.complete:
                return
            if self._stream is None:
                self._stream = iter(self.source.interpretation_steps())
            try:
                row = next(self._stream)
            except StopIteration:
                self.complete = True
                return
            if isinstance(row, InferencePhase):
                yield row
                continue
            if not isinstance(row, EvaluatedInterpretation):
                raise ValueError(
                    "Streaming meanings require completed relation factors"
                )
            self.items.append(row)
