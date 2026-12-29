"""Keep competing answers separate across worlds."""

from dataclasses import dataclass
from math import exp

from slang_core.common import UNION, log_sum_exp
from slang_core.memory import Address, Memory, Values, members
from slang_core.semantic import Composition

from ._bound_operation import BoundOperation
from ._references import SubjectChoices, condition_for

_Request = tuple[BoundOperation, tuple[BoundOperation, ...]]


@dataclass(frozen=True)
class AnswerCandidate:
    value: Values
    log_weight: float
    attribute: Address | None = None

    @property
    def weight(self) -> float:
        return exp(self.log_weight)


def _descriptions(read, conditions):
    """Fold descriptive conditions into the request. Keep operation provenance exact."""
    terms = [read.target]
    checks = []
    for condition in conditions:
        if (
            condition.target != read.target
            or isinstance(read.target, int)
            or condition.value is None
            or condition.calculated
        ):
            checks.append(condition)
            continue
        action = UNION if condition.kind == "input" else condition.kind
        terms = [
            result
            for term in terms
            for result in (
                Composition({term}) if isinstance(term, str) else term
            ).modifications(condition.attribute, condition.value, action)
        ]
    return terms, checks


def _supported(heap, target, subject, checks, local):
    for check in checks:
        ref = subject if check.target == target else check.target
        if isinstance(ref, Composition):
            ref = heap.lookup(ref)
        if ref is None or not heap.matches_all(
            [condition_for(ref, check.attribute, check.kind, check.value)], local
        ):
            return False
    return True


def _world(choices, weighted_requests, local):
    """One competition per world and axis, including one no-match alternative."""
    proposals = []
    heap = choices.heap
    for (read, conditions), prior in weighted_requests:
        terms, checks = _descriptions(read, conditions)
        for term in terms:
            if isinstance(term, int):
                if choices.available(term, local) and _supported(
                    heap, term, term, checks, local
                ):
                    yield heap.read(term, read.attribute, local), prior
                else:
                    yield None, prior
                continue
            for subject, score in choices.contributions(
                term, local, read_axis=read.attribute
            ):
                if _supported(heap, read.target, subject, checks, local):
                    proposals.append(
                        (heap.read(subject, read.attribute, local), prior, score)
                    )
    if proposals:
        missing, *weights = choices.prior.log_weights(tuple(s for _, _, s in proposals))
        yield None, max(p for _, p, _ in proposals) + missing
        for (value, prior, _), score in zip(proposals, weights, strict=True):
            yield value, prior + score


def answer_candidates(
    state: Memory, weighted_requests: list[tuple[_Request, float]]
) -> tuple[AnswerCandidate, ...]:
    candidates = []
    choices = SubjectChoices(state)
    for local, weight in state.worlds():
        matches = {}
        for value, score in _world(choices, weighted_requests, local):
            matches[value] = max(matches.get(value, score), score)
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
