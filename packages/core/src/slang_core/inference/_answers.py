"""Marginalize answer sets across the histories relevant to a query."""

from collections import defaultdict
from dataclasses import dataclass
from math import exp, log

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Address,
    Attribute,
    Expected,
    Memory,
    Removals,
    Values,
    members,
)
from slang_core.possibility import paths as possibilities

from ._context import projected_context, reference_evidence
from ._references import comparison, variable

_Request = tuple[Attribute, frozenset[tuple[Attribute, Expected]]]


@dataclass(frozen=True)
class AnswerCandidate:
    value: Values
    log_weight: float
    attribute: Address | None = None

    @property
    def weight(self) -> float:
        return exp(self.log_weight)


def answer_candidates(
    state: Memory, weighted_requests: list[tuple[list[_Request], float, object]]
) -> tuple[AnswerCandidate, ...]:
    keys = set()
    for requests, _, term in weighted_requests:
        for key, filters in requests:
            keys.add(key)
            if variable(term):
                keys.update(
                    (key[0], axis)
                    for e in term.changes
                    for axis in (e.attribute, Removals(e.attribute))
                )
            keys.update(k for k, _ in filters)
    subjects = {k[0] for k in keys}
    observations = reference_evidence(state, subjects)
    paths = defaultdict(list)
    for branch in possibilities(state.snapshots(keys | state.inherited_inputs(keys))):
        patch, support = branch.value, branch.support
        adjustment, context = projected_context(observations, support, subjects)
        history = support.log_weight + adjustment
        local = dict(patch)
        matches = defaultdict(list)
        for requests, log_prior, term in weighted_requests:
            values = []
            for key, filters in requests:
                if state.heap.matches_all(filters, local):
                    value = state.heap.read(*key, local)
                    if variable(term) or value is not None:
                        gain = (
                            comparison(state.heap, term, key[0], local)
                            if variable(term)
                            else 0
                        )
                        values.append((value, context[key[0]] + gain))
            for value, gain in values:
                matches[value].append(log_prior - log(len(values)) + gain)
        if not matches:
            paths[None].append(history)
            continue
        totals = {v: log_sum_exp(weights) for v, weights in matches.items()}
        scale = log_sum_exp(totals.values())
        for value, score in totals.items():
            paths[value].append(history + score - scale)
    normalizer = log_sum_exp(v for weights in paths.values() for v in weights)
    candidates = [
        AnswerCandidate(value, log_sum_exp(weights) - normalizer)
        for value, weights in paths.items()
    ]
    return tuple(
        sorted(
            candidates,
            key=lambda c: (-c.log_weight, sorted(map(repr, members(c.value)))),
        )
    )
