"""One semantic-feedback input source for batch, incremental and budgeted input."""

from collections import defaultdict
from copy import copy
from dataclasses import replace

from slang_core.inference import FormationMeanings, InferencePhase, ObservationSource
from slang_core.models.possibility import Alternatives

from slang_language.implementations.parsing._prefix_search import PrefixSearch


class IncrementalSource(ObservationSource):
    """Prioritize continuations without altering existing or new raw factors."""

    def __init__(self, baseline, *, confidence=1.0, prefix_steps=1):
        self.baseline = baseline
        self.engine = baseline.engine
        self.memory = baseline.memory
        self._pending = tuple(baseline._pending)
        self.confidence = confidence
        self.prefix_steps = prefix_steps
        self.session = PrefixSearch(self.engine, confidence=confidence)
        self._formations = Alternatives(self._formed())
        self._prepared = False

    @property
    def log_weight(self):
        return self.session.log_weight

    @property
    def words(self):
        return self.session.words

    @property
    def question(self):
        return self.baseline.question

    @question.setter
    def question(self, value):
        self.baseline.question = value

    def add(self, word):
        self._pending += (word,)
        self.baseline._pending += (word,)
        self.session.add(word)
        for _ in range(self.prefix_steps):
            if self.session.complete:
                break
            self.session.step()
        self._formations = Alternatives(self._formed())
        return tuple(self.session.formations)

    def prepare_input(self):
        self._prepared = True
        yield

    def in_memory(self, memory):
        source = copy(self)
        source.memory = memory
        source.session = PrefixSearch(
            self.engine, confidence=self.confidence, memory=memory
        )
        source._formations = Alternatives(source._formed())
        return source

    def context_key(self, memory):
        # Meaning priorities depend on values as well as attribute ownership.
        return frozenset(patch for patch, _ in memory.parents())

    def prepare(self):
        yield from self.prepare_input()

    def interpretations(self):
        return (
            row
            for row in self.interpretation_steps()
            if not isinstance(row, InferencePhase)
        )

    @staticmethod
    def _ready(node):
        if not node.complete:
            return False
        rebound = replace(node, arguments=(None,) * len(node.arguments))
        for index, child in enumerate(node.arguments):
            if child is None or rebound.arguments[index] == child:
                continue
            if not IncrementalSource._ready(child):
                return False
            rebound = rebound.bind(index, child)
            if rebound is None:
                return False
        return rebound == node

    def _formed(self):
        for word in self._pending[len(self.session.words) :]:
            self.session.add(word)
            for _ in range(self.prefix_steps):
                if self.session.complete:
                    break
                yield InferencePhase.SEMANTIC
                self.session.step()
                yield None
        seen = set()
        for formation in self.session.formations:
            if self._ready(formation) and formation not in seen:
                seen.add(formation)
                yield formation
        while not self.session.complete:
            yield InferencePhase.SEMANTIC
            formation = self.session.step()
            if (
                formation is not None
                and self._ready(formation)
                and formation not in seen
            ):
                seen.add(formation)
                yield formation
            else:
                yield None

    def interpretation_steps(self):
        emitted = defaultdict(set)
        meanings = FormationMeanings(self.memory, self.baseline)
        for formation in self._formations:
            if isinstance(formation, InferencePhase):
                yield formation
                continue
            yield InferencePhase.RELATION
            if formation is None:
                continue
            for reading in meanings.evaluate(formation):
                if isinstance(reading, InferencePhase):
                    yield reading
                else:
                    emitted[formation].add(reading.ownership_context.patch)
                    yield from self.engine.knowledge.apply_mood(
                        (reading,), self.baseline.question
                    )
        # No alternative is pruned. This also handles definitions not reached
        # through a single connected prefix by the prioritized traversal.
        for _ in self.baseline.prepare_input():
            yield InferencePhase.RELATION
        fallback = self.baseline.in_memory(self.memory)
        for _ in fallback.prepare():
            yield InferencePhase.RELATION
        for reading in fallback.interpretation_steps():
            if isinstance(reading, InferencePhase):
                yield reading
            elif not any(
                reading.ownership_context.matches(dict(patch))
                for patch in emitted[reading.formation]
            ):
                yield reading
