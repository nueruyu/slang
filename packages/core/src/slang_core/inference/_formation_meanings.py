"""Recognize and interpret formations through the core inference flow."""

from ._progress import InferencePhase
from ._recognition import ConceptRecognition
from ._relations import RelationEvaluator, apply_relation
from ._semantic_evaluator import SemanticEvaluator


class FormationMeanings:
    def __init__(self, memory, context):
        self.memory = memory
        self.context = context
        self.semantic = SemanticEvaluator(memory.heap.space)

    def evaluate(self, formation):
        self.semantic.update_space(self.memory.heap.space)
        for patch in self.memory.ownership_contexts():
            local = dict(patch)
            evaluator = RelationEvaluator(
                self.memory.heap.space_for(local), heap=self.memory.heap, local=local
            )
            relation = evaluator.inspect(formation)
            recognition = ConceptRecognition(
                (relation,),
                evaluator.space,
                heap=self.memory.heap,
                local=local,
                evaluator=evaluator,
                context=self.context,
            )
            for weighted in recognition.weigh_steps(relation):
                if weighted is None:
                    yield InferencePhase.RELATION
                    continue
                yield InferencePhase.SEMANTIC
                for reading in self.semantic.evaluate(formation):
                    yield apply_relation(reading, weighted)
