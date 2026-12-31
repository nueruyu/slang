"""Prepare generic formation choices and compile selected meanings lazily."""

from heapq import heappop, heappush
from itertools import count

from slang_core.possibility import Alternatives
from slang_core.semantic import TurnProjections

from ._choices import alternatives, expand_choices
from ._operations import interpret_all, iter_formation
from ._relations import RelationEvaluation, apply_relation
from ._source import ObservationSource


class FormationSource(ObservationSource):
    def __init__(self, memory, formations):
        self.memory = memory
        self.formations = frozenset(formations)
        self._meanings = {}
        self._relations = None
        self._readings = Alternatives(self._interpret())

    def interpretations(self):
        if self._relations is None:
            raise RuntimeError("Relations must be prepared before meanings")
        return iter(self._readings)

    @property
    def meanings(self):
        return {key: value.evaluated for key, value in self._meanings.items()}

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
            variants = alternatives(node)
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
            evaluator = RelationEvaluation(
                self.memory.heap.space_for(local),
                heap=self.memory.heap,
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
        for _ in self.prepare():
            pass
        return self._relations

    @property
    def relations(self):
        return self.prepare_relations()

    def _interpret(self):
        # All relation factors are determined without running the compiler.
        relations = self.relations
        projections = TurnProjections(self.memory.heap.space)
        for relation in relations:
            item = relation.formation
            if item not in self._meanings:
                self._meanings[item] = Alternatives(
                    iter_formation(item, projections)
                    if item.complete
                    else interpret_all((item,), projections.space)
                )
            for reading in self._meanings[item]:
                yield apply_relation(reading, relation)
