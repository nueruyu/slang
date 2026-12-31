"""Inspect operand ownership before inference and retain alternative meanings."""

from dataclasses import dataclass, replace
from math import fsum, log

from slang_core.memory import OwnershipContext, ownership_patch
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
        # Only undo alternatives introduced by preview operand allocation.
        # Independent caller-supplied interpretations remain independent.
        if r.requirements:
            if base in previews:
                continue
            previews.add(base)
        result.append(base)
    return tuple(result)


class OperandWeights:
    """One allocation shared by all interpretations of the same operand context."""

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
        self.choices = {}
        self.best = {}

    def _prepare(self, group):
        if group in self.best:
            return
        candidates = {}
        missing = set()
        for r in self._requirements(group):
            if r is None:
                yield
                continue
            score = r.fitness(self.space, heap=self.heap, local=self.local)
            self.fitness[r] = score
            key = r.meaning, r.novel
            candidates[key] = max(candidates.get(key, 0), score)
            if score == 0:
                missing.add(key)
            yield
        known = [
            (term, score) for (term, novel), score in candidates.items() if not novel
        ]
        inferred = [
            (term, novel)
            for (term, novel), score in candidates.items()
            if novel or (term, novel) in missing
        ]
        new_mass, old = self.novelty.weights(tuple(score for _, score in known))
        if not inferred:
            total = fsum(old)
            old = tuple(w / total for w in old)
        for (term, score), weight in zip(known, old, strict=True):
            options = [(False, weight)]
            if (term, False) in missing:
                options.append((True, new_mass / len(inferred)))
            self.choices[group, term, False] = tuple(options)
        for term, novel in inferred:
            if novel:
                self.choices[group, term, True] = ((True, new_mass / len(inferred)),)
        self.best[group] = candidates

    def weigh(self, reading):
        return (row for row in self.weigh_steps(reading) if row is not None)

    def weigh_steps(self, reading):
        """Retain unfinished operand allocation without emitting partial weights."""
        if isinstance(reading, PreparedInterpretation):
            yield reading
            return
        requirements = tuple(dict.fromkeys(reading.requirements))
        options = []
        for r in requirements:
            yield from self._prepare(r.group)
            score = self.fitness[r]
            best = self.best[r.group][r.meaning, r.novel]
            scale = (self.novelty.floor + (1 - self.novelty.floor) * score) / (
                self.novelty.floor + (1 - self.novelty.floor) * best
            )
            options.append(
                tuple(
                    (new, weight if new else weight * scale)
                    for new, weight in self.choices[r.group, r.meaning, r.novel]
                    if not new or r.novel or score == 0
                )
            )
        for selected in ranked_combinations(options, weight=lambda choice: choice[1]):
            score = fsum(log(weight) for _, weight in selected)
            if reading.formation and reading.formation.source.novel:
                score += log(self.novelty.floor)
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


def prepare_interpretations(readings, state, *, local=None):
    """Complete direct core callers' relation factors before semantic execution."""
    fixed = tuple(r for r in readings if isinstance(r, PreparedInterpretation))
    pending = tuple(r for r in readings if not isinstance(r, PreparedInterpretation))
    if not pending:
        return fixed
    results = list(fixed)
    seen = set()
    contexts = (
        (ownership_patch(local.items()),)
        if local is not None
        else state.ownership_contexts()
    )
    for patch in contexts:
        if patch in seen:
            continue
        seen.add(patch)
        local = dict(patch)
        bases = tuple(
            replace(
                r,
                requirements=tuple(
                    req.in_world(state.heap, local) for req in r.requirements
                ),
            )
            for r in unweighted_interpretations(pending)
        )
        for reading in weigh_interpretations(
            bases,
            state.heap.space_for(local),
            heap=state.heap,
            local=local,
        ):
            results.append(
                PreparedInterpretation.prepare(reading, OwnershipContext(patch))
            )
    return tuple(results)
