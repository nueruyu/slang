"""Shared input preparation and interpretation streams for equivalent ownership."""

from slang_core.implementations.search._replay import ResultReplay
from slang_core.inference._progress import InferencePhase
from slang_core.inference.ports._input import InterpretationStream
from slang_core.models.possibility._interpretation import EvaluatedInterpretation


class SourceCache(InterpretationStream):
    def __init__(self, source):
        self.source = source
        self.ready = False
        self._prepare = iter(source.prepare())
        self._results = ResultReplay(self._readings(), transient=(InferencePhase,))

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
    def items(self):
        return self._results.items

    @property
    def complete(self):
        return self._results.complete

    @property
    def readings(self):
        return iter(self._results)

    def _readings(self):
        for row in self.source.interpretation_steps():
            if not isinstance(row, (InferencePhase, EvaluatedInterpretation)):
                raise ValueError(
                    "Streaming meanings require completed relation factors"
                )
            yield row
