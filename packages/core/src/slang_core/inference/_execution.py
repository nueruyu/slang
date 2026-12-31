"""Evaluate candidate operations against a single pre-turn snapshot."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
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
from ._operands import prepare_interpretations
from ._operations import Interpretation
from ._updates import update_steps


@dataclass(frozen=True)
class Execution:
    _readings: tuple[Interpretation, ...] | Callable[[], tuple[Interpretation, ...]]
    committed: Patch = frozenset()
    answer: Values = None
    query: bool = False
    unresolved: bool = False
    candidates: tuple[AnswerCandidate, ...] = ()
    duplicate: bool = False
    published: bool = False
    verification: tuple[float, ...] = ()
    proposed: tuple[tuple[BoundOperation, ...], ...] = ()

    @cached_property
    def readings(self) -> tuple[Interpretation, ...]:
        return self._readings() if callable(self._readings) else self._readings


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


def execute(
    state: Memory,
    readings: tuple[Interpretation, ...],
    *,
    confidence: float = 1.0,
    observation_id: str | None = None,
) -> Execution:
    observation = Observation(readings, confidence, observation_id)
    return observe(state, observation)


def observe(state: Memory, observation: Observation) -> Execution:
    from slang_core.possibility import Work

    work = Work(observe_steps(state, observation))
    work.run()
    return work.result


def observe_steps(state: Memory, observation: Observation):
    """Yield between semantic work units; publish only a complete observation."""
    readings = observation.interpretations
    # Formations carry newly introduced definitions across the public handoff.
    # Register vocabulary only; this must not publish branch-local facts.
    pending = [r.formation for r in readings if r.formation is not None]
    introduced = set()
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.source.novel:
            introduced.add(node.source.concept.id)
        pending.extend(c for c in node.arguments if c is not None)
    state.heap.introduce(introduced)
    confidence = observation.confidence
    observation_id = observation.id
    readings = prepare_interpretations(readings, state)
    viable = [r for r in readings if r.viable]
    if not viable:
        return Execution(readings, unresolved=True)

    groups = defaultdict(list)
    for reading in viable:
        groups[reading.result_kind].append(reading)
    queries = groups[ResultKind.QUERY]
    checks = groups[ResultKind.VERIFY]
    statements = groups[ResultKind.STATEMENT]
    if queries or checks:
        result = yield from _query_steps(state, readings, queries, confidence)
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
    if not statements:
        return Execution(readings, unresolved=len({r.expression for r in viable}) > 1)
    if observation_id is not None and observation_id in state.observation_ids:
        return Execution(readings, duplicate=True)
    with state.heap.temporary():
        result = yield from _update_steps(state, readings, viable, confidence)
    if observation_id is not None and (not result.unresolved or result.published):
        state.observation_ids.add(observation_id)
    return result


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
) -> Execution:
    candidates = yield from query_candidate_steps(state, readings, confidence)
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


def _update_steps(state, readings, viable, confidence):
    result = yield from update_steps(state, viable, confidence)
    if result is None:
        return Execution(readings, unresolved=True)
    children, subjects = result
    changes = state.advance(children, subjects=subjects)
    return Execution(
        readings,
        frozenset(changes),
        unresolved=len({edit for _, edit, _ in children}) > 1,
        published=True,
    )
