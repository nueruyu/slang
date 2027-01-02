"""Reference traversal for experiments; scoring uses the production source."""

from copy import copy

from slang_core.models.possibility import Alternatives
from slang_language import ContinuationParser, Engine, IncrementalSource, TextSource


class ContinuationSource(IncrementalSource):
    def __init__(self, baseline, *, confidence=1.0):
        super().__init__(baseline, confidence=confidence)
        self.parser = ContinuationParser(self.engine, self._pending)
        self._formations = Alternatives(self.parser.formations())

    def in_memory(self, memory):
        source = copy(self)
        source.memory = memory
        return source

    def context_key(self, memory):
        return frozenset(memory.ownership_contexts())

    def prepare_input(self):
        if self._prepared:
            return
        for word in self._pending:
            self.engine.recognize((word,))
            yield
        self._prepared = True


class ContinuationEngine(Engine):
    def create_source(self, words=(), *, question=False, confidence=1.0):
        return ContinuationSource(
            TextSource(self, words, question=question), confidence=confidence
        )


class ExhaustiveEngine(Engine):
    """Small-case reference using the complete relation chart."""

    def create_source(self, words=(), *, question=False, confidence=1.0):
        return TextSource(self, words, question=question)
