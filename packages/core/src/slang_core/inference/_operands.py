"""Inspect operand ownership before inference and retain alternative meanings."""

from dataclasses import dataclass, replace
from itertools import product
from math import fsum, log

from slang_core.possibility import Novelty
from slang_core.semantic import Composition


@dataclass(frozen=True)
class OperandRequirement:
    operation: object
    target: object
    meaning: str | Composition
    attributes: frozenset[str]
    novel: bool = False

    def fitness(self, space):
        concept = (
            self.meaning.materialize(-1)
            if isinstance(self.meaning, Composition)
            else space.concepts[self.meaning]
        )
        fields = concept.resolved_attributes(space.concepts)
        return float(self.attributes <= fields.keys())

    @property
    def group(self):
        return self.operation, self.target, self.attributes


def weigh_interpretations(readings, space, novelty=Novelty()):
    """Weight choices in each operand context using the strongest known meaning.

    Each target's inferred-attribute reading and newly named reading share the
    new mass. Multiple interpretations of existing meaning share the existing
    mass. Missing ownership is inspected before any inference is performed.
    """
    readings = tuple(readings)
    groups = {}
    for reading in readings:
        for r in reading.requirements:
            groups.setdefault(r.group, {})[r.meaning, r.novel] = r.fitness(space)
    choices = {}
    for group, candidates in groups.items():
        known = [
            (term, score) for (term, novel), score in candidates.items() if not novel
        ]
        inferred = [
            (term, novel)
            for (term, novel), score in candidates.items()
            if novel or score == 0
        ]
        new_mass, old = novelty.weights(tuple(score for _, score in known))
        if not inferred:
            total = fsum(old)
            old = tuple(w / total for w in old)
        for (term, score), weight in zip(known, old, strict=True):
            options = [(False, weight)]
            if score == 0:
                options.append((True, new_mass / len(inferred)))
            choices[group, term, False] = tuple(options)
        for term, novel in inferred:
            if novel:
                choices[group, term, True] = ((True, new_mass / len(inferred)),)
    results = []
    for reading in readings:
        requirements = tuple(dict.fromkeys(reading.requirements))
        options = [choices[r.group, r.meaning, r.novel] for r in requirements]
        for selected in product(*options):
            score = fsum(log(weight) for _, weight in selected)
            # A whole observation may itself be a new name. With no outer
            # operand yet, retain the novelty floor rather than a unit bonus.
            if reading.formation and reading.formation.source.novel:
                score += log(novelty.floor)
            results.append(
                replace(
                    reading,
                    operand_log_weight=score,
                    inferred_attributes=frozenset(
                        r
                        for r, (new, _) in zip(requirements, selected, strict=True)
                        if new
                    ),
                )
            )
    return tuple(results)
