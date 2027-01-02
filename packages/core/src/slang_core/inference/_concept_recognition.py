"""Recognize existing and new concepts using optional relational evidence."""

from collections import defaultdict
from dataclasses import replace
from math import fsum, log

from slang_core.inference._relation_evaluator import RelationEvaluator
from slang_core.inference.ports._recognition_context import RecognitionContext
from slang_core.models.possibility import Novelty, ranked_combinations
from slang_core.models.possibility._choices import alternatives, expand_choices
from slang_core.models.possibility._interpretation import EvaluatedInterpretation


def concept_nodes(formations, *, store=None):
    """Visit retained concepts without expanding combinations of their children."""
    pending = list(formations)
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        options = store.variants(node) if store is not None else alternatives(node)
        if options:
            pending.extend(options)
            continue
        yield node
        pending.extend(child for child in node.arguments if child is not None)


def source_extent(node):
    return node.source.extent or (
        frozenset({node.source.key}) if node.source.key is not None else frozenset()
    )


def unweighted_interpretations(readings):
    result = []
    previews = set()
    for reading in readings:
        if isinstance(reading, EvaluatedInterpretation):
            result.append(reading)
            continue
        base = replace(
            reading, recognition_log_weight=0.0, inferred_attributes=frozenset()
        )
        if reading.requirements:
            if base in previews:
                continue
            previews.add(base)
        result.append(base)
    return tuple(result)


class ConceptRecognition:
    """Weight concept interpretations; operand evaluation supplies evidence only."""

    def __init__(
        self,
        readings,
        space,
        novelty=Novelty(),
        *,
        heap=None,
        local=None,
        context: RecognitionContext | None = None,
        evaluator=None,
    ):
        self.novelty = novelty
        self.space = space
        self.heap = heap
        self.local = local
        self.evaluator = evaluator or RelationEvaluator(space, heap=heap, local=local)
        self.fitness = {}
        self._attribute_weights = {}
        self._concept_weights = {}
        self._nodes = defaultdict(list)
        groups = defaultdict(list)
        readings = tuple(readings)
        for reading in readings:
            if not isinstance(reading, EvaluatedInterpretation):
                for requirement in reading.requirements:
                    groups[requirement.group].append(requirement)
        for node in concept_nodes(
            r.formation for r in readings if r.formation is not None
        ):
            self._nodes[node.extent].append(node)
        self._new_ids = {
            node.source.concept.id
            for nodes in self._nodes.values()
            for node in nodes
            if self._new(node)
        }
        self.context = context
        self._groups = groups

    def _candidates(self, extent):
        if self.context is not None:
            yield from self.context.recognition_candidates(extent)
            return
        yield from self._explicit_candidates(extent)

    def _requirements(self, group):
        yield from self._groups[group]
        if self.context is not None:
            yield from self.context.requirements(self.evaluator, group)

    def _explicit_candidates(self, extent):
        for node in self._nodes[extent]:
            yield from expand_choices(node)

    def is_new(self, meaning):
        return meaning in self._new_ids or (
            self.heap is not None
            and meaning in self.heap.introduced
            and not self.heap.has_facts(meaning, self.local or {})
        )

    def _new(self, node):
        return node.source.novel and not (
            self.heap is not None
            and self.heap.has_facts(node.source.concept.id, self.local or {})
        )

    def _fitness(self, requirement):
        if requirement not in self.fitness:
            self.fitness[requirement] = requirement.fitness(
                self.space, heap=self.heap, local=self.local
            )
        return self.fitness[requirement]

    def _prepare_attributes(self, group):
        if group not in self._attribute_weights:
            best = 0.0
            for requirement in self._requirements(group):
                if requirement is not None and not self.is_new(requirement.meaning):
                    best = max(best, self._fitness(requirement))
                    if best == 1:
                        break
                yield
            self._attribute_weights[group] = self.novelty.new(best)

    def _recognize(self, node, context):
        scope = source_extent(node)
        attributes = frozenset().union(*(r.attributes for r in context))
        role = node.exposed.id if context else None
        key = scope, role, attributes
        if key not in self._concept_weights:
            best = 0.0
            for candidate in self._candidates(scope):
                yield
                if candidate is None or self._new(candidate):
                    continue
                if role is not None and not candidate.exposed.accepts(role):
                    continue
                score = yield from self._existing_fit(candidate, attributes, scope)
                best = max(best, score)
                if best == 1:
                    break
            self._concept_weights[key] = self.novelty.new(best)
        return self._concept_weights[key]

    def _existing_fit(self, candidate, attributes, scope):
        """Carry inner recognition once; use unmodified fitness for existing fields."""
        if not attributes <= self.evaluator.ownership(candidate):
            return 0.0
        requirements = self.evaluator.inspect(candidate).requirements
        inferred = set()
        score = 1.0
        for node, context in self._new_recognitions(candidate, requirements):
            if source_extent(node) == scope:
                # An interpretation containing this same new recognition cannot
                # supply independent evidence against that recognition.
                return 0.0
            score *= yield from self._recognize(node, context)
            inferred.update(context)
        for requirement in requirements:
            if requirement not in inferred:
                score *= self._fitness(requirement)
            yield
            if score == 0:
                break
        return score

    def _new_recognitions(self, formation, requirements):
        seen = set()
        for node in concept_nodes((formation,)) if formation is not None else ():
            key = node.source.key, node.source.concept.id
            if key not in seen and self._new(node):
                seen.add(key)
                context = tuple(
                    r for r in requirements if r.target == source_extent(node)
                )
                yield node, context

    def weigh(self, reading):
        return (row for row in self.weigh_steps(reading) if row is not None)

    def weigh_steps(self, reading):
        if isinstance(reading, EvaluatedInterpretation):
            yield reading
            return
        requirements = tuple(dict.fromkeys(reading.requirements))
        inferred = set()
        factors = []
        for node, context in self._new_recognitions(reading.formation, requirements):
            factor = yield from self._recognize(node, context)
            factors.append(log(factor))
            inferred.update(context)
        options = []
        active = []
        for requirement in requirements:
            if requirement in inferred:
                continue
            score = self._fitness(requirement)
            choices = [(False, self.novelty.existing(score))]
            if score == 0:
                yield from self._prepare_attributes(requirement.group)
                choices.append((True, self._attribute_weights[requirement.group]))
            options.append(tuple(choices))
            active.append(requirement)
            yield
        for selected in ranked_combinations(options, weight=lambda choice: choice[1]):
            yield replace(
                reading,
                recognition_log_weight=fsum((*factors, *(log(w) for _, w in selected))),
                inferred_attributes=frozenset(inferred)
                | frozenset(
                    r for r, (new, _) in zip(active, selected, strict=True) if new
                ),
            )


def weigh_interpretations(readings, space, novelty=Novelty(), *, heap=None, local=None):
    readings = unweighted_interpretations(readings)
    recognition = ConceptRecognition(readings, space, novelty, heap=heap, local=local)
    return tuple(
        result for reading in readings for result in recognition.weigh(reading)
    )
