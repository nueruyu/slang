"""Marginalize answer sets across the histories relevant to a query."""

from collections import defaultdict
from dataclasses import dataclass
from math import exp, log

from slang.common import log_sum_exp
from slang.memory import Address, Attribute, State, Values, members

_Request = tuple[Attribute, frozenset[tuple[Attribute, Address | None]]]


@dataclass(frozen=True)
class AnswerCandidate:
    value: Values
    log_weight: float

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
    paths = defaultdict(list)
    for patch, support in state.snapshots(keys | state.inherited_inputs(keys)).items():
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
                        values.append((value, state.heap.subject_context(key[0])))
            for value, context in values:
                matches[value].append(log_prior - log(len(values)) + context)
        if not matches:
            paths[None].append(support.log_weight)
            continue
        totals = {v: log_sum_exp(weights) for v, weights in matches.items()}
        scale = log_sum_exp(totals.values())
        for value, score in totals.items():
            paths[value].append(support.log_weight + score - scale)
    candidates = [
        AnswerCandidate(value, log_sum_exp(weights)) for value, weights in paths.items()
    ]
    return tuple(
        sorted(
            candidates,
            key=lambda c: (-c.log_weight, sorted(map(repr, members(c.value)))),
        )
    )
