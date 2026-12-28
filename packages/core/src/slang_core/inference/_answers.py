"""Keep competing answers separate across worlds."""

from dataclasses import dataclass
from math import exp

from slang_core.common import log_sum_exp
from slang_core.memory import Address, Attribute, Expected, Memory, Values, members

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
    state: Memory, weighted_requests: list[tuple[list[_Request], float]]
) -> tuple[AnswerCandidate, ...]:
    candidates = []
    for local, weight in state.worlds():
        matches = {}
        for requests, log_prior in weighted_requests:
            for key, filters in requests:
                if state.heap.matches_all(filters, local):
                    value = state.heap.read(*key, local)
                    if value is not None:
                        matches[value] = max(log_prior, matches.get(value, log_prior))
        if not matches:
            candidates.append(AnswerCandidate(None, weight))
            continue
        # A world does not lose rank merely because it has more referents.
        peak = max(matches.values())
        for value, score in matches.items():
            candidates.append(AnswerCandidate(value, weight + score - peak))
    scale = log_sum_exp(c.log_weight for c in candidates)
    candidates = [AnswerCandidate(c.value, c.log_weight - scale) for c in candidates]
    return tuple(
        sorted(
            candidates,
            key=lambda c: (-c.log_weight, sorted(map(repr, members(c.value)))),
        )
    )
