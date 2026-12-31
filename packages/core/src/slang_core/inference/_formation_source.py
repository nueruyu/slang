"""Prepare generic formation choices and compile selected meanings lazily."""

from slang_core.possibility import Alternatives

from ._progress import EvaluationPhase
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

    def prepare(self):
        if self._relations is not None:
            return
        streams = []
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
        self.memory.heap.introduce(introduced)
        if names - self.memory.heap.space.concepts.keys():
            raise ValueError("Formation definitions are missing from memory")
        subjects = self.memory.ownership_subjects(names)
        for patch in self.memory.ownership_contexts(subjects):
            local = dict(patch)
            evaluator = RelationEvaluator(
                self.memory.heap.space_for(local),
                heap=self.memory.heap,
                local=local,
                subjects=subjects,
            )
            catalogs = []
            for packed in self.store.roots:
                catalogs.append(
                    evaluator.inspect(
                        packed,
                        operands=lambda node: self.store.operands(
                            node, evaluator.operand_dependencies
                        ),
                        variants=self.store.variants,
                    )
                )
                yield
            weights = evaluator.weights(catalogs)
            streams.append(self.search.explore(evaluator, weights))
        self._relations = Alternatives(
            relation for stream in streams for relation in stream
        )

    def prepare_relations(self):
        for _ in self.prepare():
            pass
        return self._relations

    @property
    def relations(self):
        return self.prepare_relations()

    def _interpret(self):
        # All relation factors are determined without running the compiler.
        relations = self.relations
        self._semantics = SemanticEvaluator(self.memory.heap.space)
        relations = iter(relations)
        while True:
            yield EvaluationPhase.RELATION
            relation = next(relations, None)
            yield EvaluationPhase.SEMANTIC
            if relation is None:
                return
            for reading in self._semantics.evaluate(relation.formation):
                yield apply_relation(reading, relation)
