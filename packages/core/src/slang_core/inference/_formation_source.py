"""Prepare generic formation choices and compile selected meanings lazily."""

from copy import copy
from functools import partial

from slang_core.possibility import Alternatives

from ._progress import EvaluationPhase
from ._recognition import ConceptRecognition
from ._relations import RelationEvaluator, apply_relation
from ._semantic_evaluator import SemanticEvaluator
from ._source import ObservationSource


class FormationSource(ObservationSource):
    def __init__(self, memory, formations, *, store, search):
        self.memory = memory
        self.formations = frozenset(formations)
        self.store = store(self.formations)
        self.search = search(self.store)
        self._semantics = None
        self._relations = None
        self._readings = Alternatives(self._interpret())
        self._names = None

    def in_memory(self, memory):
        source = copy(self)
        source.memory = memory
        source._semantics = None
        source._relations = None
        source._readings = Alternatives(source._interpret())
        return source

    def context_key(self, memory):
        subjects = memory.ownership_subjects(self._names)
        return frozenset(memory.ownership_contexts(subjects))

    def interpretations(self):
        if self._relations is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return (row for row in self._readings if not isinstance(row, EvaluationPhase))

    def interpretation_steps(self):
        if self._relations is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return iter(self._readings)

    @property
    def meanings(self):
        return self._semantics.results if self._semantics else {}

    @property
    def complete(self):
        return self._readings.complete

    def prepare_input(self):
        if self._names is not None:
            return
        pending = list(self.formations)
        seen = set()
        names = set()
        introduced = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            variants = self.store.variants(node)
            if variants:
                pending.extend(variants)
            else:
                names.add(node.source.concept.id)
                if node.source.novel:
                    introduced.add(node.source.concept.id)
                pending.extend(child for child in node.arguments if child is not None)
            yield
        self.memory.heap.introduce(introduced)
        if names - self.memory.heap.space.concepts.keys():
            raise ValueError("Formation definitions are missing from memory")
        self._names = frozenset(names)

    def prepare(self):
        if self._relations is not None:
            return
        yield from self.prepare_input()
        streams = []
        subjects = self.memory.ownership_subjects(self._names)
        for patch in self.memory.ownership_contexts(subjects):
            local = dict(patch)
            evaluator = RelationEvaluator(
                self.memory.heap.space_for(local),
                heap=self.memory.heap,
                local=local,
                subjects=subjects,
            )
            weights = ConceptRecognition(
                (),
                evaluator.space,
                heap=self.memory.heap,
                local=local,
                evaluator=evaluator,
                requirements=partial(self.store.requirements, evaluator),
                candidates=self.store.recognition_candidates,
            )
            yield
            streams.append(self.search.explore(evaluator, weights))
        self._relations = Alternatives(
            relation for stream in streams for relation in stream
        )

    @property
    def relations(self):
        return (
            row for row in self.relation_steps() if not isinstance(row, EvaluationPhase)
        )

    def relation_steps(self):
        for _ in self.prepare():
            pass
        return iter(self._relations)

    def _interpret(self):
        # All relation factors are determined without running the compiler.
        self._semantics = SemanticEvaluator(self.memory.heap.space)
        yield EvaluationPhase.RELATION
        for relation in self.relation_steps():
            if isinstance(relation, EvaluationPhase):
                yield relation
                continue
            yield EvaluationPhase.SEMANTIC
            for reading in self._semantics.evaluate(relation.formation):
                yield apply_relation(reading, relation)
            yield EvaluationPhase.RELATION
        yield EvaluationPhase.SEMANTIC
