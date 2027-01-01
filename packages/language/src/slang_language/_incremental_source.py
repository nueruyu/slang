"""One semantic-feedback input source for batch, incremental and budgeted input."""

from collections import defaultdict
from copy import copy
from dataclasses import replace

from slang_core.inference import (
    ConceptRecognition,
    EvaluationPhase,
    ObservationSource,
    RelationEvaluator,
    SemanticEvaluator,
    apply_relation,
)
from slang_core.possibility import Alternatives

from ._optimization._prefix_search import PrefixSearch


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
            if not isinstance(row, EvaluationPhase)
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
                yield EvaluationPhase.SEMANTIC
                self.session.step()
                yield None
        seen = set()
        for formation in self.session.formations:
            if self._ready(formation) and formation not in seen:
                seen.add(formation)
                yield formation
        while not self.session.complete:
            yield EvaluationPhase.SEMANTIC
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
        space = self.memory.heap.space
        semantics = SemanticEvaluator(space)
        contexts = tuple(self.memory.ownership_contexts())
        full_evaluators = {}

        def requirement_options(group, local, evaluator, patch, recognition):
            # Fitness is bounded by one. A known fitting member establishes
            # the exact maximum without exhausting the wider candidate scope.
            if any(
                not recognition.is_new(r.meaning) and r.fitness(evaluator.space) == 1
                for r in local
            ):
                yield from local
                return
            yield from self.baseline.prepare_input()
            if patch not in full_evaluators:
                full_evaluators[patch] = RelationEvaluator(
                    self.memory.heap.space_for(dict(patch)),
                    heap=self.memory.heap,
                    local=dict(patch),
                )
            yield from self.baseline.formation_source.store.requirements(
                full_evaluators[patch], group
            )

        def candidates(extent):
            yield from self.baseline.prepare_input()
            yield from self.baseline.formation_source.store.recognition_candidates(
                extent
            )

        for formation in self._formations:
            if isinstance(formation, EvaluationPhase):
                yield formation
                continue
            yield EvaluationPhase.RELATION
            if formation is None:
                continue
            if self.memory.heap.space is not space:
                space = self.memory.heap.space
                semantics = SemanticEvaluator(space)
            for patch in contexts:
                evaluator = RelationEvaluator(
                    self.memory.heap.space_for(dict(patch)),
                    heap=self.memory.heap,
                    local=dict(patch),
                )
                relation = evaluator.inspect(formation)
                groups = defaultdict(list)
                for requirement in relation.requirements:
                    groups[requirement.group].append(requirement)
                weights = ConceptRecognition(
                    (relation,),
                    evaluator.space,
                    heap=self.memory.heap,
                    local=dict(patch),
                    evaluator=evaluator,
                    candidates=candidates,
                    requirements=lambda group: requirement_options(
                        group, groups[group], evaluator, patch, weights
                    ),
                )
                for weighted in weights.weigh_steps(relation):
                    if weighted is None:
                        yield EvaluationPhase.RELATION
                        continue
                    yield EvaluationPhase.SEMANTIC
                    for reading in semantics.evaluate(formation):
                        prepared = apply_relation(reading, weighted)
                        emitted[formation].add(patch)
                        yield from self.engine.knowledge.apply_mood(
                            (prepared,), self.baseline.question
                        )
        # No alternative is pruned. This also handles definitions not reached
        # through a single connected prefix by the experimental traversal.
        for _ in self.baseline.prepare_input():
            yield EvaluationPhase.RELATION
        fallback = self.baseline.in_memory(self.memory)
        for _ in fallback.prepare():
            yield EvaluationPhase.RELATION
        for reading in fallback.interpretation_steps():
            if isinstance(reading, EvaluationPhase):
                yield reading
            elif not any(
                reading.ownership_context.matches(dict(patch))
                for patch in emitted[reading.formation]
            ):
                yield reading
