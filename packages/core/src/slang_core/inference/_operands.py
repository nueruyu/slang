"""Inspect operand ownership before inference and retain alternative meanings."""

from dataclasses import dataclass, replace
from math import fsum, log

from slang_core.possibility import Novelty, ranked_combinations
from slang_core.semantic import Composition

from ._interpretation import PreparedInterpretation


@dataclass(frozen=True)
class OperandRequirement:
    operation: object
    target: object
    meaning: str | int | Composition
    attributes: frozenset[str]
    novel: bool = False
    bound: str | int | Composition | None = None

    def fitness(self, space, *, heap=None, local=None):
        meaning = self.meaning if self.bound is None else self.bound
        if heap is not None:
            space = heap.space_for(local or {})
        if isinstance(meaning, Composition):
            concept = meaning.materialize(-1)
        elif heap is not None and isinstance(meaning, int):
            concept = heap.origin(meaning).materialize(meaning)
        else:
            concept = space.concepts[meaning]
        fields = concept.attribute_axes(space.concepts)
        if heap is not None:
            if isinstance(meaning, Composition):
                for name in concept.identities(space.concepts):
                    if name != concept.id:
                        fields |= frozenset(heap.observed_axes(name, local or {}))
            else:
                fields |= frozenset(heap.observed_axes(meaning, local or {}))
        return float(self.attributes <= fields)

    def in_world(self, heap, local, targets=None):
        meaning = (targets or {}).get(self.meaning, self.meaning)
        remembered = not isinstance(meaning, Composition) and heap.has_facts(
            meaning, local
        )
        return replace(self, bound=meaning, novel=self.novel and not remembered)

    @property
    def group(self):
        return self.operation, self.target, self.attributes


def unweighted_interpretations(readings):
    """Discard preview weights before evaluating the same choices in a world."""
    result = []
    previews = set()
    for r in readings:
        if isinstance(r, PreparedInterpretation):
            result.append(r)
            continue
        base = replace(r, operand_log_weight=0.0, inferred_attributes=frozenset())
        # Only undo alternatives introduced by preview operand evaluation.
        # Independent caller-supplied interpretations remain independent.
        if r.requirements:
            if base in previews:
                continue
            previews.add(base)
        result.append(base)
    return tuple(result)


class OperandWeights:
    """Multiply operand factors without distributing mass between alternatives."""

    def __init__(
        self,
        readings,
        space,
        novelty=Novelty(),
        *,
        heap=None,
        local=None,
        requirements=None,
    ):
        self.novelty = novelty
        self.space = space
        self.heap = heap
        self.local = local
        groups = {}
        for reading in readings:
            if not isinstance(reading, PreparedInterpretation):
                for requirement in reading.requirements:
                    groups.setdefault(requirement.group, []).append(requirement)
        self._requirements = requirements or groups.__getitem__
        self.fitness = {}
        self.new_weights = {}

    def _prepare(self, group):
        if group in self.new_weights:
            return
        best = 0.0
        for requirement in self._requirements(group):
            if requirement is None:
                yield
                continue
            score = requirement.fitness(self.space, heap=self.heap, local=self.local)
            self.fitness[requirement] = score
            if not requirement.novel:
                best = max(best, score)
            yield
        self.new_weights[group] = self.novelty.new(best)

    def weigh(self, reading):
        return (row for row in self.weigh_steps(reading) if row is not None)

    def weigh_steps(self, reading):
        """Retain unfinished operand evaluation without emitting partial weights."""
        if isinstance(reading, PreparedInterpretation):
            yield reading
            return
        requirements = tuple(dict.fromkeys(reading.requirements))
        options = []
        for r in requirements:
            yield from self._prepare(r.group)
            score = self.fitness[r]
            choices = []
            if not r.novel:
                choices.append((False, self.novelty.existing(score)))
            if r.novel or score == 0:
                choices.append((True, self.new_weights[r.group]))
            options.append(tuple(choices))
        for selected in ranked_combinations(options, weight=lambda choice: choice[1]):
            score = fsum(log(weight) for _, weight in selected)
            yield replace(
                reading,
                operand_log_weight=score,
                inferred_attributes=frozenset(
                    r for r, (new, _) in zip(requirements, selected, strict=True) if new
                ),
            )


def weigh_interpretations(readings, space, novelty=Novelty(), *, heap=None, local=None):
    readings = unweighted_interpretations(readings)
    weights = OperandWeights(readings, space, novelty, heap=heap, local=local)
    return tuple(result for reading in readings for result in weights.weigh(reading))
