"""Evaluate candidate operations against a single pre-turn snapshot."""

from dataclasses import dataclass, replace
from math import exp, isclose, isfinite

from slang_core.common import UNION
from slang_core.memory import (
    Memory,
    Patch,
    Values,
)
from slang_core.relational import ResultKind

from ._answers import AnswerCandidate, query_candidate_steps
from ._bound_operation import BoundOperation
from ._concept_lookup import verification_requests
from ._interpretation import Interpretation, PreparedInterpretation
from ._progress import EvaluationPhase
from ._updates import update_steps


@dataclass(frozen=True)
class Execution:
    readings: tuple[Interpretation, ...]
    committed: Patch = frozenset()
    answer: Values = None
    query: bool = False
    unresolved: bool = False
    candidates: tuple[AnswerCandidate, ...] = ()
    duplicate: bool = False
    published: bool = False
    verification: tuple[float, ...] = ()
    proposed: tuple[tuple[BoundOperation, ...], ...] = ()


@dataclass(frozen=True)
class Observation:
    """One observation can have many mutually exclusive interpretations."""

    interpretations: tuple[Interpretation, ...]
    confidence: float = 1.0
    id: str | None = None

    def __post_init__(self):
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Observation confidence must be in [0, 1]")
        if self.id is not None and (not isinstance(self.id, str) or not self.id):
            raise ValueError("Expected a nonempty observation ID")


def evaluate_steps(
    state,
    readings,
    *,
    confidence=1.0,
    observation_id=None,
    completed=None,
    answers=None,
):
    """Evaluate selected readings through their resulting worlds before the next.

    Publication and result-kind precedence still wait for the complete input.
    Completed rows have raw weights, not a globally normalized probability.
    """
    Observation((), confidence, observation_id)
    retained = []
    rows = [] if completed is None else completed
    query = False
    statement = False

    def selected():
        nonlocal query, statement
        for reading in readings:
            if isinstance(reading, EvaluationPhase):
                yield reading
                continue
            if not isinstance(reading, PreparedInterpretation):
                raise ValueError(
                    "Streaming meanings require completed relation factors"
                )
            retained.append(reading)
            if not reading.viable:
                yield reading
                continue
            if reading.result_kind in {ResultKind.QUERY, ResultKind.VERIFY}:
                query = True
            statement |= reading.result_kind is ResultKind.STATEMENT
            yield reading

    duplicate = observation_id is not None and observation_id in state.observation_ids
    with state.heap.temporary():
        result = yield from update_steps(state, selected(), confidence, completed=rows)
        if statement and not query and not duplicate and result is not None:
            execution = _publish_updates(state, tuple(retained), result)
            if observation_id is not None:
                state.observation_ids.add(observation_id)
            return execution
    rows.clear()
    readings = tuple(retained)
    viable = [r for r in readings if r.viable]
    queries = [r for r in viable if r.result_kind is ResultKind.QUERY]
    checks = [r for r in viable if r.result_kind is ResultKind.VERIFY]
    statements = [r for r in viable if r.result_kind is ResultKind.STATEMENT]
    if query:
        result = yield from _query_steps(
            state, readings, queries, confidence, completed=answers
        )
        if checks or statements:
            verification = []
            for reading in checks:
                verification.append((yield from _verify_steps(state, reading)))
            return replace(
                result,
                proposed=tuple(r.operations for r in checks + statements),
                answer=None,
                verification=tuple(verification),
            )
        return result
    if statement and duplicate:
        return Execution(readings, duplicate=True)
    return Execution(
        readings,
        unresolved=not viable or statement or len({r.expression for r in viable}) > 1,
    )


def _verify_steps(state: Memory, reading: Interpretation):
    """Strongest history witnessing every requested predicate, without writing."""
    # A verification measures support for the entire proposition in the
    # current memory. No past event is inferred from a matching result.
    operations = reading.operations + tuple(
        replace(e, kind=UNION) for e in reading.expectations
    )
    groups = []
    for target in dict.fromkeys(e.target for e in operations):
        conditions = tuple(e for e in operations if e.target == target)
        options = [
            filters
            for _, filters in verification_requests(
                state.heap, conditions[0], conditions
            )
        ]
        groups.append(options)
    strongest = 0.0
    for local, log_weight in state.worlds():
        yield
        if all(
            any(state.heap.matches_all(filters, local) for filters in options)
            for options in groups
        ):
            strongest = max(strongest, exp(log_weight))
    return strongest


def _query_steps(
    state: Memory,
    all_readings: tuple[Interpretation, ...],
    readings: list[Interpretation],
    confidence: float,
    *,
    completed=None,
) -> Execution:
    candidates = yield from query_candidate_steps(
        state, readings, confidence, completed=completed
    )
    multiple = any(
        len({e for e in r.operations if e.kind == "read"}) > 1 for r in readings
    )
    answer = None
    if candidates and not multiple and len({c.attribute for c in candidates}) == 1:
        first = candidates[0]
        if all(
            c.value == first.value or not isclose(first.weight, c.weight)
            for c in candidates[1:]
        ):
            answer = first.value
    return Execution(
        all_readings, query=True, answer=answer, candidates=tuple(candidates)
    )


def _publish_updates(state, readings, result):
    children, subjects = result
    changes = state.advance(children, subjects=subjects)
    return Execution(
        readings,
        frozenset(changes),
        unresolved=len({edit for _, edit, _ in children}) > 1,
        published=True,
    )
