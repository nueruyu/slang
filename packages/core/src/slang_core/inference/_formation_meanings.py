"""Shared relation recognition and meaning evaluation for selected formations."""

from slang_core.inference._concept_recognition import ConceptRecognition
from slang_core.inference._progress import InferencePhase
from slang_core.inference._relation_evaluator import RelationEvaluator, apply_relation
from slang_core.inference._semantic_evaluator import SemanticEvaluator


class FormationMeanings:
    def __init__(self, memory, context):
        self.memory = memory
        self.context = context
        self.semantic = SemanticEvaluator(memory.heap.space)

    @property
    def results(self):
        return self.semantic.results

    def _recognition(self, patch, subjects=None, formation=None):
        local = dict(patch)
        evaluator = RelationEvaluator(
            self.memory.heap.space_for(local),
            heap=self.memory.heap,
            local=local,
            subjects=subjects,
        )
        relations = () if formation is None else (evaluator.inspect(formation),)
        recognition = ConceptRecognition(
            relations,
            evaluator.space,
            heap=self.memory.heap,
            local=local,
            evaluator=evaluator,
            context=self.context,
        )

        return recognition, relations[0] if relations else None

    def relations(self, search, subjects=None):
        for patch in self.memory.ownership_contexts(subjects):
            recognition, _ = self._recognition(patch, subjects)
            yield InferencePhase.RELATION
            yield from search.explore(recognition.evaluator, recognition)

    def apply(self, relation):
        self.semantic.update_space(self.memory.heap.space)
        yield InferencePhase.SEMANTIC
        for reading in self.semantic.evaluate(relation.formation):
            yield apply_relation(reading, relation)

    def evaluate(self, formation):
        for patch in self.memory.ownership_contexts():
            recognition, relation = self._recognition(patch, formation=formation)
            for weighted in recognition.weigh_steps(relation):
                if weighted is None:
                    yield InferencePhase.RELATION
                else:
                    yield from self.apply(weighted)
