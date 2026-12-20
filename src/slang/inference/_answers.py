"""Marginalize answer sets across the histories relevant to a query."""

from collections import defaultdict
from dataclasses import dataclass
from math import exp, log

from slang.common import log_sum_exp
from slang.memory import Address, Attribute, State, Values, members

from ._context import projected_context, reference_evidence

_Request = tuple[Attribute, frozenset[tuple[Attribute, Address | None]]]


@dataclass(frozen=True)
class AnswerCandidate:
    value: Values
    log_weight: float
    attribute: Address | None = None

    @property
    def weight(self) -> float:
        return exp(self.log_weight)


def answer_candidates(
    state: State, weighted_requests: list[tuple[list[_Request], float]]
) -> tuple[AnswerCandidate, ...]:
    keys = set()
    for requests, _ in weighted_requests:
        for key, filters in requests:
            keys.add(key)
            keys.update(k for k, _ in filters)
    subjects = {k[0] for k in keys}
    observations = reference_evidence(state, subjects)
    paths = defaultdict(list)
    for patch, support in state.snapshots(keys | state.inherited_inputs(keys)).items():
        adjustment, context = projected_context(observations, support, subjects)
        history = support.log_weight + adjustment
        local = dict(patch)
        matches = defaultdict(list)
        for requests, log_prior in weighted_requests:
            values = []
            for key, filters in requests:
                if all(
                    state.heap.matches(state.heap.read(*k, local), v)
                    for k, v in filters
                ):
                    value = state.heap.read(*key, local)
                    if value is not None:
                        values.append((value, context[key[0]]))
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
