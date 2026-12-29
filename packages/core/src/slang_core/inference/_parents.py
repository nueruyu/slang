"""Extend each world with independent explanations of newly observed fields."""

from itertools import product
from math import fsum

from slang_core.memory import Parents, Presence
from slang_core.scoring import Comparison, log_score
from slang_core.semantic import (
    Composition,
    TurnProjections,
    parent_candidates,
)


def _observed(heap, name, local):
    # Keep examples separate: ownership can generalize, individual values cannot.
    return {
        subject: fields
        for subject in sorted({name, *heap.instances(name)}, key=repr)
        if (
            subject not in heap.conditional
            or local.get((subject, Presence())) == subject
        )
        and (fields := heap.observations(subject, local))
    }


def _axes(examples):
    return {axis for fields in examples.values() for axis in fields}


def _score(projections, examples, parent):
    comparisons = tuple(
        comparison
        for values in examples.values()
        for comparison in Comparison.connection(
            projections,
            Composition(frozenset(), attributes=values),
            parent or Composition(frozenset()),
        )
    )
    return log_score(0.0, comparisons, 1.0)


def infer_parents(heap, before, patch, confidence):
    local = before | patch
    choices = []
    projections = TurnProjections(heap.space)
    for name in sorted(heap.introduced):
        fields = _observed(heap, name, local)
        previous = _observed(heap, name, before)
        if fields == previous:
            continue
        current = next(iter(heap.field(name, Parents(), before).coordinates), None)
        if _axes(fields) != _axes(previous):
            candidates = (
                *parent_candidates(heap.space, _axes(fields), exclude=heap.introduced),
                None,
            )
        else:
            # New values update the existing explanation without duplicating forks.
            candidates = (current,)
        previous_score = _score(projections, previous, current)
        options = [
            (
                (name, Parents()),
                frozenset({parent}) if parent else frozenset(),
                confidence * (_score(projections, fields, parent) - previous_score),
            )
            for parent in candidates
        ]
        choices.append(options)
    for selected in product(*choices):
        yield (
            patch | {key: value for key, value, _ in selected},
            fsum(w for _, _, w in selected),
        )
