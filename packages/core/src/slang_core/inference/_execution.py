"""Evaluate candidate effects against a single pre-turn snapshot."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from math import exp, isclose, isfinite, log

from slang_core.common import UNION, log_sum_exp
from slang_core.memory import (
    Memory,
    NegativeValues,
    Patch,
    Values,
)
from slang_core.relational import ResultKind
from slang_core.scoring import log_score

from ._answers import AnswerCandidate, answer_candidates
from ._operations import Effect, Interpretation
from ._references import verification_requests
from ._updates import updates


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
    proposed: tuple[tuple[Effect, ...], ...] = ()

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
    readings = observation.interpretations
    confidence = observation.confidence
    observation_id = observation.id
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
        result = _query(state, readings, queries, confidence)
        if checks or statements:
            return replace(
                result,
                proposed=tuple(r.effects for r in checks + statements),
                answer=None,
                verification=tuple(_verify(state, r) for r in checks),
            )
        return result
    if not statements:
        return Execution(readings, unresolved=len({r.expression for r in viable}) > 1)
    if observation_id is not None and observation_id in state.observation_ids:
        return Execution(readings, duplicate=True)
    with state.heap.temporary():
        result = _update(state, readings, viable, confidence)
    if observation_id is not None and (not result.unresolved or result.published):
        state.observation_ids.add(observation_id)
    return result


def _verify(state: Memory, reading: Interpretation) -> float:
    """Strongest history witnessing every requested predicate, without writing."""
    # A verification measures support for the entire proposition in the
    # current memory. No past event is inferred from a matching result.
    effects = reading.effects + tuple(
        replace(e, kind=UNION) for e in reading.expectations
    )
    groups = []
    for target in dict.fromkeys(e.target for e in effects):
        conditions = tuple(e for e in effects if e.target == target)
        options = [
            filters
            for _, filters in verification_requests(
                state.heap, conditions[0], conditions
            )
        ]
        groups.append(options)
    strongest = 0.0
    for local, log_weight in state.worlds():
        if all(
            any(state.heap.matches_all(filters, local) for filters in options)
            for options in groups
        ):
            strongest = max(strongest, exp(log_weight))
    return strongest


def _query(
    state: Memory,
    all_readings: tuple[Interpretation, ...],
    readings: list[Interpretation],
    confidence: float,
) -> Execution:
    by_axis = defaultdict(list)
    multiple = False
    for reading in readings:
        reads = tuple(dict.fromkeys(e for e in reading.effects if e.kind == "read"))
        conditions = tuple(e for e in reading.effects if e.kind != "read")
        weight = log_score(reading.log_prior, reading.comparisons, confidence) - log(
            len(reads)
        )
        multiple |= len(reads) > 1
        for read in reads:
            by_axis[read.attribute].append(((read, conditions), weight))
    if not by_axis:
        return Execution(all_readings, query=True)
    masses = {axis: log_sum_exp(w for _, w in rows) for axis, rows in by_axis.items()}
    scale = log_sum_exp(masses.values())
    candidates = []
    answer = None
    for axis, weighted in by_axis.items():
        options = answer_candidates(state, weighted)
        candidates.extend(
            replace(c, attribute=axis, log_weight=c.log_weight + masses[axis] - scale)
            for c in options
        )
    if not multiple and len(by_axis) == 1:
        first = candidates[0]
        if all(
            c.value == first.value or not isclose(first.weight, c.weight)
            for c in candidates[1:]
        ):
            answer = first.value
    return Execution(
        all_readings, query=True, answer=answer, candidates=tuple(candidates)
    )


def _update(state, readings, viable, confidence):
    result = updates(state, viable, confidence)
    if result is None:
        return Execution(readings, unresolved=True)
    children, subjects = result
    if not children:
        return Execution(readings)
    changes = state.advance(children, subjects=subjects)
    return Execution(
        readings,
        frozenset((k, v) for k, v in changes if not isinstance(k[1], NegativeValues)),
        unresolved=len({edit for _, edit, _ in children}) > 1,
        published=True,
    )
