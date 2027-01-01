"""Opt-in continuation search; production Engine remains unchanged.

This prototype first explores lexical slot continuations. The original chart
remains a deferred source of implicit, disconnected-prefix and multiword
alternatives. It also supplies novelty factors whose maxima need that wider
comparison scope. No semantic comparison or answer value guides the parser.
"""

from collections import defaultdict
from copy import copy
from dataclasses import replace

from slang_core.inference import (
    ConceptRecognition,
    Evaluation,
    EvaluationPhase,
    ObservationSource,
    RelationalChoices,
    RelationEvaluator,
    SemanticEvaluator,
    apply_relation,
    expand_choices,
)
from slang_core.possibility import Alternatives
from slang_language import Engine
from slang_language._text_source import text_sources
from slang_language.slots import SlotChart


class ContinuationParser:
    """Read forward into pending operands, closing them before outer extensions."""

    def __init__(self, engine, words):
        self.engine = engine
        self.words = tuple(words)
        self.chart = SlotChart(engine.knowledge)
        self.seeds = {}
        self.sources = {}
        self.source_order = {}
        self.packed = {}
        self.binds = 0
        self.visits = 0

    def _seeds(self, position):
        if position not in self.seeds:
            self.chart.update_knowledge(self.engine.knowledge)
            nodes = tuple(
                self.chart._seed(
                    sense.concept_id,
                    position,
                    sense.prior,
                    sense.shape,
                    sense.novel,
                )
                for sense in self.engine.knowledge.lexicon.lookup(self.words[position])
            )
            groups = defaultdict(list)
            for index, node in enumerate(nodes):
                groups[node.shape].append(node.source)
                self.source_order[node.source] = index
            self.sources.update(
                {(position, shape): tuple(sources) for shape, sources in groups.items()}
            )
            # All meanings with the same declared slots use one structural
            # continuation. Their original priors and novelty remain separate.
            self.seeds[position] = tuple(
                next(node for node in nodes if node.shape == shape) for shape in groups
            )
        return self.seeds[position]

    def _read(self, start, required=None):
        if start == len(self.words):
            return
        for seed in self._seeds(start):
            for item in self._grow(seed, start + 1):
                if item is None:
                    yield None
                elif required is None or self._accepts(item[0], required):
                    yield item

    def _accepts(self, node, required):
        return node.exposed.accepts(required)

    def _bind(self, node, index, child):
        return node.bind(index, child)

    def _grow(self, node, end):
        self.visits += 1
        yield None
        # Return to a waiting parent as soon as this operand fits. Its caller
        # decides whether a still-open target can be supplied by a shared slot.
        yield node, end
        if end == len(self.words):
            return
        for index, slot in node.openings("after"):
            for child in self._read(end, slot.shape):
                if child is None:
                    yield None
                    continue
                operand, following = child
                self.binds += 1
                result = self._bind(node, index, operand)
                if result is not None:
                    yield from self._grow(result, following)
        # A following operator may accept the completed prefix on its left.
        for parent in self._seeds(end):
            for index, slot in parent.openings("before"):
                if not self._accepts(node, slot.shape):
                    continue
                self.binds += 1
                result = self._bind(parent, index, node)
                if result is not None:
                    yield from self._grow(result, end + 1)

    def _pack(self, node):
        if node not in self.packed:
            arguments = tuple(
                self._pack(arg) if arg else None for arg in node.arguments
            )
            variants = tuple(
                replace(node, source=source, arguments=arguments)
                for source in self.sources[node.source.key, node.shape]
            )
            first = variants[0]
            self.packed[node] = (
                first
                if len(variants) == 1
                else RelationalChoices(
                    frozenset(variants),
                    first.shape,
                    first.exposed,
                    first.extent,
                    first.partitions,
                )
            )
        return self.packed[node]

    def structures(self):
        seen = set()
        for item in self._read(0):
            if item is None:
                yield None
                continue
            node, end = item
            if end == len(self.words) and node.complete and node not in seen:
                seen.add(node)
                yield self._pack(node)

    def formations(self):
        for structure in self.structures():
            if structure is None:
                yield None
            else:
                yield from expand_choices(
                    structure,
                    order=lambda variants: sorted(
                        variants, key=lambda node: self.source_order[node.source]
                    ),
                )


class ContinuationSource(ObservationSource):
    """Prioritize continuations without altering existing or new raw factors."""

    def __init__(self, baseline):
        self.baseline = baseline
        self.engine = baseline.engine
        self.memory = baseline.memory
        self.words = baseline._pending
        self.parser = ContinuationParser(self.engine, self.words)
        self._formations = Alternatives(self.parser.formations())
        self._prepared = False

    def prepare_input(self):
        if self._prepared:
            return
        for word in self.words:
            self.engine.recognize((word,))
            yield
        self._prepared = True

    def in_memory(self, memory):
        source = copy(self)
        source.memory = memory
        return source

    def context_key(self, memory):
        return frozenset(memory.ownership_contexts())

    def prepare(self):
        yield from self.prepare_input()

    def interpretations(self):
        return (
            row
            for row in self.interpretation_steps()
            if not isinstance(row, EvaluationPhase)
        )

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


class ContinuationEngine(Engine):
    """Evaluation-only engine using the same semantic and result pipeline."""

    def evaluate(self, text, *, confidence=1.0, observation_id=None):
        sources = (ContinuationSource(source) for source in text_sources(self, text))
        return Evaluation(
            self.memory, sources, confidence=confidence, observation_id=observation_id
        )
