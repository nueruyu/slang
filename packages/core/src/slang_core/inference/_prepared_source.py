"""Shared input preparation and interpretation streams for equivalent ownership."""

from slang_core.relational import ResultKind

from ._interpretation import PreparedInterpretation
from ._progress import EvaluationPhase


class PreparedSource:
    def __init__(self, stage, source):
        self.stage = stage
        self.source = source
        self.ready = False
        self._prepare = iter(source.prepare())
        self.parents = []
        self.items = []
        self.kinds = set()
        self._stream = None
        self.complete = False

    def prepare_steps(self):
        while not self.ready:
            yield EvaluationPhase.RELATION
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
            if isinstance(row, EvaluationPhase):
                yield row
                continue
            if not isinstance(row, PreparedInterpretation):
                raise ValueError(
                    "Streaming meanings require completed relation factors"
                )
            self.items.append(row)
            if row.viable:
                self.kinds.add(row.result_kind)
            self.stage.refresh()
            if row.viable and row.result_kind is ResultKind.VERIFY:
                self.stage.check(row)

    @property
    def active(self):
        return any(parent.path.valid for parent in self.parents)
