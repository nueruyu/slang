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


def infer_parents(heap, before, patch, confidence):
    local = before | patch
    choices = []
    for name in sorted(heap.introduced):
        fields = _observed(heap, name, local)
        previous = _observed(heap, name, before)
        if _axes(fields) == _axes(previous):
            continue
        candidates = parent_candidates(
            heap.space, _axes(fields), exclude=heap.introduced
        )
        projections = TurnProjections(heap.space)
        requests = tuple(
            Composition(frozenset(), attributes=values)
            for subject, values in fields.items()
            if any(s == subject for s, _ in patch)
        )
        options = []
        for parent in (*candidates, None):
            comparisons = tuple(
                comparison
                for request in requests
                for comparison in Comparison.connection(
                    projections, request, parent or Composition(frozenset())
                )
            )
            options.append(
                (
                    (name, Parents()),
                    frozenset({parent}) if parent else frozenset(),
                    log_score(0.0, comparisons, confidence),
                )
            )
        choices.append(options)
    for selected in product(*choices):
        yield (
            patch | {key: value for key, value, _ in selected},
            fsum(w for _, _, w in selected),
        )
