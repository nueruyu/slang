"""Keep competing answers separate across worlds."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import exp, log

from slang_core.common import UNION, log_sum_exp
from slang_core.memory import Address, Memory, Values, members
from slang_core.scoring import log_score
from slang_core.semantic import Composition

from ._bound_operation import BoundOperation
from ._comparison import world_comparisons
from ._concept_lookup import ConceptLookup, condition_for
from ._operands import prepare_interpretations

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
        missing, *weights = choices.weights.log_weights(
            tuple(s for _, _, s in proposals)
        )
        yield None, max(p for _, p, _ in proposals) + missing
        for (value, prior, _), score in zip(proposals, weights, strict=True):
            yield value, prior + score


def _world_candidates(choices, requests, local, weight):
    matches = {}
    for value, score in _world(choices, requests, local):
        matches[value] = max(matches.get(value, score), score)
    if not matches:
        return [AnswerCandidate(None, weight)]
    scale = log_sum_exp(matches.values())
    return [
        AnswerCandidate(value, weight + score - scale)
        for value, score in matches.items()
    ]


def _normalize(candidates):
    scale = log_sum_exp(c.log_weight for c in candidates)
    return tuple(
        sorted(
            (replace(c, log_weight=c.log_weight - scale) for c in candidates),
            key=lambda c: (-c.log_weight, sorted(map(repr, members(c.value)))),
        )
    )


def answer_candidates(state: Memory, weighted_requests: list[tuple[_Request, float]]):
    choices = ConceptLookup(state)
    return _normalize(
        [
            candidate
            for local, weight in state.worlds()
            for candidate in _world_candidates(
                choices, weighted_requests, local, weight
            )
        ]
    )


def query_candidate_steps(state, readings, confidence, *, completed=None):
    """Keep the reading, requested axis and inheritance in the same world."""
    if not readings:
        return ()
    readings = prepare_interpretations(readings, state)
    choices = ConceptLookup(state)
    candidates = [] if completed is None else completed
    for local, prior in state.worlds():
        yield
        by_axis = defaultdict(list)
        local_readings = (
            r
            for r in readings
            if r.relation_world is None or r.relation_world.matches(local)
        )
        for reading in local_readings:
            yield
            reads = tuple(
                dict.fromkeys(e for e in reading.operations if e.kind == "read")
            )
            conditions = tuple(e for e in reading.operations if e.kind != "read")
            comparisons = world_comparisons(state.heap, reading.comparisons, local)
            weight = log_score(reading.log_prior, comparisons, confidence) - log(
                len(reads)
            )
            for read in reads:
                by_axis[read.attribute].append(((read, conditions), weight))
        masses = {
            axis: log_sum_exp(w for _, w in rows) for axis, rows in by_axis.items()
        }
        scale = log_sum_exp(masses.values())
        for axis, requests in by_axis.items():
            candidates.extend(
                replace(c, attribute=axis)
                for c in _world_candidates(
                    choices, requests, local, prior + masses[axis] - scale
                )
            )
        yield
    return _normalize(candidates) if candidates else ()


def query_candidates(state, readings, confidence):
    from slang_core.possibility import Work

    work = Work(query_candidate_steps(state, readings, confidence))
    work.run()
    return work.result
