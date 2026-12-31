"""Retain relations while observations arrive; compute meanings on demand."""

from heapq import heappop, heappush
from itertools import count

from slang_core.inference import (
    RelationEvaluation,
    apply_relation,
    execute,
    interpret_all,
    iter_formation,
)
from slang_core.inference.slots import Occurrence
from slang_core.possibility import Alternatives, Work
from slang_core.semantic import TurnProjections

from ._choices import alternatives, expand_choices
from ._optimization._index import ShapeIndex
from .language._tokenization import _TERMINATORS, scan
from .slots import SlotChart, _TextFormation


class Understanding:
    """One open relational sequence; adding tokens never publishes partial facts.

    Unexecuted expressions remain available alongside unfinished relations.
    A boundary publishes their independent operations, not a chosen best reading.
    Token boundaries belong to the language adapter, not to the core.
    """

    def __init__(self, engine, *, confidence=1.0, observation_id=None):
        self.engine = engine
        self.confidence = confidence
        self.observation_id = observation_id
        self.chart = SlotChart(engine.knowledge, ShapeIndex, concepts=self._concepts)
        self.words = []
        self.formations = frozenset()
        self._meanings = {}
        self._relations = None
        self._meaning_work = None
        self._readings = []
        self._closed = False
        self._execution = None
        self.executions = []
        self._segment = 0

    def _concepts(self, words, start, end):
        if len(words) == 1:
            return
        self.engine._introduce(words)
        senses = self.engine.knowledge.lexicon.lookup(" ".join(words))
        self.chart._knowledge = self.engine.knowledge
        for sense in senses:
            yield _TextFormation(
                Occurrence(
                    (start, end),
                    self.engine.knowledge.concepts[sense.concept_id],
                    sense.shape,
                    extent=frozenset(range(start, end)),
                    novel=sense.novel,
                ),
                (),
                sense.shape,
            )

    def add(self, word):
        if self._closed:
            raise ValueError("Cannot append to a closed understanding")
        if not word or word.split() != [word]:
            raise ValueError("add expects one complete lexical token")
        if word in _TERMINATORS + self.engine.knowledge.question_marks:
            if self.words:
                self._publish(question=word in self.engine.knowledge.question_marks)
                self._reset()
            return self.formations
        self.engine._recognize((word,))
        self.chart._knowledge = self.engine.knowledge
        self.formations = self.chart.add(word)
        self.words.append(word)
        self._relations = None
        self._meaning_work = None
        self._readings = []
        return self.formations

    def feed(self, text):
        """Append text with complete token boundaries; a chunk is not a sentence."""
        for word in scan(text, self.engine.knowledge.question_marks):
            self.add(word)
        return self.formations

    def _reset(self):
        self._segment += 1
        self.chart = SlotChart(
            self.engine.knowledge, ShapeIndex, concepts=self._concepts
        )
        self.words = []
        self.formations = frozenset()
        self._meanings.clear()
        self._relations = None
        self._meaning_work = None
        self._readings = []

    def _publish(self, *, question=False):
        readings = self.engine.knowledge.apply_mood(self.interpretations, question)
        identity = self.observation_id
        if identity is not None and self._segment:
            identity = f"{identity}:{self._segment}"
        self._execution = execute(
            self.engine.memory,
            readings,
            confidence=self.confidence,
            observation_id=identity,
        )
        self.executions.append(self._execution)
        return self._execution

    def prepare_relation_steps(self):
        if self._relations is not None:
            return
        streams = []
        pending = list(self.formations)
        seen = set()
        names = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            variants = alternatives(node)
            if variants:
                pending.extend(variants)
            else:
                names.add(node.source.concept.id)
                pending.extend(child for child in node.arguments if child is not None)
        subjects = self.engine.memory.ownership_subjects(names)
        for patch in self.engine.memory.ownership_contexts(subjects):
            local = dict(patch)
            evaluator = RelationEvaluation(
                self.engine.memory.heap.space_for(local),
                heap=self.engine.memory.heap,
                local=local,
                subjects=subjects,
            )
            catalogs = []
            for packed in self.formations:
                catalogs.append(
                    evaluator.inspect(
                        packed,
                        expand=expand_choices,
                        choices=alternatives,
                    )
                )
                yield
            weights = evaluator.weights(catalogs)
            for packed in self.formations:
                streams.append(self._relation_choices(packed, evaluator, weights))
        self._relations = Alternatives(self._relation_frontier(streams))

    @staticmethod
    def _relation_choices(packed, evaluator, weights):
        for selected in expand_choices(packed):
            yield from weights.weigh(evaluator.inspect(selected))

    @staticmethod
    def _relation_frontier(streams):
        # Order the available frontier by completed relation factors. Unvisited
        # combinations are not claimed to be lower than every evaluated one.
        sequence = count()
        pending = []
        for stream in streams:
            candidate = next(stream, None)
            if candidate is not None:
                heappush(
                    pending, (-candidate.log_weight, next(sequence), candidate, stream)
                )
        while pending:
            _, _, candidate, stream = heappop(pending)
            yield candidate
            following = next(stream, None)
            if following is not None:
                heappush(
                    pending, (-following.log_weight, next(sequence), following, stream)
                )

    def prepare_relations(self):
        for _ in self.prepare_relation_steps():
            pass
        return self._relations

    @property
    def relations(self):
        return self.prepare_relations()

    def _evaluate_meanings(self):
        # All relation factors are determined without running the compiler.
        relations = self.relations
        projections = TurnProjections(self.engine.knowledge.space)
        for relation in relations:
            item = relation.formation
            if item not in self._meanings:
                self._meanings[item] = Alternatives(
                    iter_formation(item, projections)
                    if item.complete
                    else interpret_all((item,), projections.space)
                )
            for reading in self._meanings[item]:
                self._readings.append(apply_relation(reading, relation))
                yield

    def evaluate_meanings(self, seconds=None):
        """Resume semantic computation; unvisited choices remain retained."""
        if self._meaning_work is None:
            self._meaning_work = Work(self._evaluate_meanings())
        self._meaning_work.run(seconds)
        return tuple(self._readings)

    @property
    def meaning_complete(self):
        return self._meaning_work is not None and self._meaning_work.complete

    @property
    def interpretations(self):
        return self.evaluate_meanings()

    @property
    def meanings(self):
        return {key: value.evaluated for key, value in self._meanings.items()}

    def finish(self, *, question=False):
        if self._closed:
            return self._execution
        if self.words or self._execution is None:
            self._publish(question=question)
        self._closed = True
        return self._execution
