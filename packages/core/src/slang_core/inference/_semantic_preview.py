"""Read-only semantic priorities using the same recognition and evidence rules."""

from dataclasses import dataclass, replace

from slang_core.possibility import combinations
from slang_core.relational import ResultKind
from slang_core.semantic import Composition

from ._concept_lookup import ConceptLookup
from ._evidence import _Input
from ._recognition import ConceptRecognition
from ._relations import Relation, RelationEvaluator
from ._semantic_evaluator import SemanticEvaluator


@dataclass(frozen=True)
class _PreviewReading:
    formation: object
    term: object
    subject: object
    pending: bool
    log_weight: float
    relation_log_weight: float
    selection_log_weight: float
    comparison_contribution: float
    operations: tuple
    expectations: tuple
    world: frozenset
    world_index: int
    selections: tuple


class SemanticPreview:
    def __init__(self, memory, *, candidates, requirements, confidence=1.0):
        self.memory = memory
        self._candidate_source = candidates
        self._requirement_source = requirements
        self.confidence = confidence
        self.semantic = SemanticEvaluator(memory.heap.space)
        self._space = memory.heap.space
        self.cache = {}
        self.evaluations = 0
        self.evidence_cache = {}
        self.choices = ConceptLookup(memory)
        self.fitting = {}
        self.contributions = {}

    @property
    def results(self):
        return self.semantic.results

    def refresh(self):
        self.cache.clear()
        self.fitting.clear()
        self._refresh_space()

    def _refresh_space(self):
        space = self.memory.heap.space
        if space is not self._space:
            values = self.semantic._results
            self.semantic = SemanticEvaluator(space)
            self.semantic._results = values
            self._space = space

    def _fragments(self, node):
        available = self._available(node)
        if available.complete:
            for reading in self.semantic.evaluate(available):
                if reading.conflicts and any(node.vacancies) and not reading.operations:
                    targets = tuple(
                        dict.fromkeys(
                            available.arguments[op.target]
                            for op in available.shape.operations
                            if isinstance(op.target, int)
                            and available.arguments[op.target] is not None
                        )
                    )
                    for selected in combinations(
                        self._fragments(target) for target in targets
                    ):
                        yield (reading, *(part for group in selected for part in group))
                else:
                    yield (reading,)
        else:
            children = tuple(dict.fromkeys(c for c in node.arguments if c is not None))
            for selected in combinations(self._fragments(child) for child in children):
                yield tuple(reading for group in selected for reading in group)

    def _available(self, node):
        args = []
        for slot, child in zip(node.shape.slots, node.arguments, strict=True):
            current = self._available(child) if child is not None else None
            args.append(
                None
                if slot.optional and current is not None and not current.complete
                else current
            )
        return (
            replace(node, arguments=tuple(args))
            if tuple(args) != node.arguments
            else node
        )

    def _requirements(self, group, local_requirements, evaluator, recognition):
        selected = [r for r in local_requirements if r.group == group]
        yield from selected
        key = frozenset((evaluator.local or {}).items()), group
        fitting = next(
            (
                r
                for r in selected
                if not recognition.is_new(r.meaning) and r.fitness(evaluator.space) == 1
            ),
            None,
        )
        if fitting is not None:
            self.fitting[key] = fitting
            return
        if key in self.fitting:
            yield self.fitting[key]
            return
        for requirement in self._requirement_source(evaluator, group):
            yield requirement
            if (
                requirement is not None
                and not recognition.is_new(requirement.meaning)
                and requirement.fitness(evaluator.space) == 1
            ):
                # One is the exact upper bound, not a guessed unseen fit.
                self.fitting[key] = requirement
                return

    def _candidates(self, extent):
        yield from self._candidate_source(extent)

    def inspect(self, node):
        self._refresh_space()
        if node in self.cache:
            return self.cache[node]
        self.evaluations += 1
        rows = []
        for fragments in self._fragments(node):
            rows.extend(self._inspect_outcome(node, fragments))
        self.cache[node] = tuple(rows)
        return self.cache[node]

    def _inspect_outcome(self, node, fragments):
        memory = self.memory
        terms = []
        comparisons = []
        expectations = []
        operations = []
        for reading in fragments:
            terms.extend(e.target for e in (*reading.operations, *reading.expectations))
            if isinstance(reading.expression, Composition) and not any(
                op.result_kind is ResultKind.ROLE
                for op in reading.formation.shape.operations
            ):
                terms.append(reading.expression)
            comparisons.extend(reading.comparisons)
            expectations.extend(reading.expectations)
            operations.extend(reading.operations)
        terms = tuple(dict.fromkeys(t for t in terms if t is not None))
        comparisons = tuple(dict.fromkeys(comparisons))
        expectations = tuple(dict.fromkeys(expectations))
        rows = []
        for world_index, (patch, support) in enumerate(memory.parents()):
            local = dict(patch)
            evaluator = RelationEvaluator(
                memory.heap.space_for(local), heap=memory.heap, local=local
            )
            relation = Relation(
                node,
                evaluator.requirements(
                    request
                    for request in evaluator.requests((node,))
                    if request[1].complete
                ),
                ownership_context=evaluator.context,
            )
            weights = ConceptRecognition(
                (relation,),
                evaluator.space,
                heap=memory.heap,
                local=local,
                evaluator=evaluator,
                candidates=self._candidates,
                requirements=lambda group: self._requirements(
                    group, relation.requirements, evaluator, weights
                ),
            )
            weighted = next(weights.weigh(relation), None)
            if weighted is None:
                continue
            candidates = []
            for term in terms:
                key = term, frozenset(local.items())
                if key not in self.contributions:
                    self.contributions[key] = tuple(
                        address
                        for address, _ in self.choices.contributions(term, local)
                    )
                candidates.append(self.contributions[key])
            # Negative handles denote unallocated alternatives only in this
            # read-only preview. They are never returned as stored concepts.
            options = [(*group, -(i + 1)) for i, group in enumerate(candidates)]
            for subjects in combinations(options):
                selected = dict(zip(terms, subjects, strict=True))
                inputs = _Input(
                    memory.heap.facts(),
                    frozenset(local.items()),
                    comparisons,
                    tuple(selected.items()),
                    tuple(candidates),
                    tuple(replace(e, target=selected[e.target]) for e in expectations),
                    memory.selection_weights,
                    weighted.log_weight,
                )
                if inputs not in self.evidence_cache:
                    self.evidence_cache[inputs] = inputs.evaluate(
                        memory.heap, {}, self.confidence, 0
                    )
                evidence = self.evidence_cache[inputs]
                pending = not node.complete or any(r.conflicts for r in fragments)
                pairs = tuple(selected.items()) or ((None, None),)
                # These rows expose selections in the same joint hypothesis;
                # their weights must never be summed over these projections.
                for term, subject in pairs:
                    rows.append(
                        _PreviewReading(
                            node,
                            term,
                            subject,
                            pending,
                            support.log_weight + evidence.log_weight,
                            weighted.log_weight,
                            evidence.log_prior - weighted.log_weight,
                            evidence.contribution,
                            tuple(operations),
                            expectations,
                            frozenset(patch),
                            world_index,
                            tuple(selected.items()),
                        )
                    )
        return rows

    def priority(self, node):
        rows = self.inspect(node)
        return max((r.log_weight for r in rows), default=float("-inf"))
