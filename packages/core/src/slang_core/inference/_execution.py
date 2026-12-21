"""Evaluate candidate effects against a single pre-turn snapshot."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from math import isfinite, log

from slang_core.common import log_sum_exp
from slang_core.memory import (
    Confidence,
    Memory,
    Patch,
    Removals,
    Values,
)
from slang_core.relational import ResultKind
from slang_core.scoring import log_score

from ._answers import AnswerCandidate, answer_candidates
from ._operations import Effect, Interpretation
from ._references import requests_for, variable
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
        return Execution(
            readings,
            unresolved=len(
                {r.meaning if r.meaning is not None else r.expression for r in viable}
            )
            > 1,
        )
    if observation_id is not None and observation_id in state.observation_ids:
        return Execution(readings, duplicate=True)
    with state.heap.temporary():
        result = _update(state, readings, viable, confidence)
    if observation_id is not None and (not result.unresolved or result.published):
        state.observation_ids.add(observation_id)
    return result


def _verify(state: Memory, reading: Interpretation) -> float:
    """Mass of histories witnessing every requested predicate, without writing."""
    # A verification measures support for the entire proposition in the
    # current memory. No past event is inferred from a matching result.
    effects = reading.effects + tuple(
        replace(e, kind="include") for e in reading.expectations
    )
    groups = []
    keys = set()
    for target in dict.fromkeys(e.target for e in effects):
        conditions = tuple(e for e in effects if e.target == target)
        options = [
            filters
            for _, filters in requests_for(state.heap, conditions[0], conditions)
        ]
        keys.update(key for filters in options for key, _ in filters)
        groups.append(options)
    total = 0.0
    for patch, support in state.snapshots(keys | state.inherited_inputs(keys)).items():
        local = dict(patch)
        if all(
            any(state.heap.matches_all(filters, local) for filters in options)
            for options in groups
        ):
            total += support.weight
    return total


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
            options = list(requests_for(state.heap, read, conditions))
            by_axis[read.attribute].append((options, weight, read.target))
    if not by_axis:
        return Execution(all_readings, query=True)
    masses = {
        axis: log_sum_exp(w for _, w, _ in rows) for axis, rows in by_axis.items()
    }
    scale = log_sum_exp(masses.values())
    candidates = []
    answer = None
    for axis, weighted in by_axis.items():
        requests = [request for options, _, _ in weighted for request in options]
        keys = {key for key, _ in requests}
        # A reference can bind an existing subject whose requested value
        # is unknown. A witness for another subject cannot settle that read.
        if any(variable(term) for _, _, term in weighted):
            options = answer_candidates(state, weighted)
        else:
            agreed = (
                state.resolve_filtered(requests)
                if any(filters for _, filters in requests)
                else state.resolve(keys)
            )
            options = (
                (AnswerCandidate(agreed, 0.0),)
                if agreed is not None
                else answer_candidates(state, weighted)
            )
        if not multiple and len(by_axis) == 1 and len(options) == 1:
            answer = options[0].value
        candidates.extend(
            replace(c, attribute=axis, log_weight=c.log_weight + masses[axis] - scale)
            for c in options
        )
    return Execution(
        all_readings, query=True, answer=answer, candidates=tuple(candidates)
    )


def _update(state, readings, viable, confidence):
    result = updates(state, viable, confidence)
    if result is None:
        return Execution(readings, unresolved=True)
    branches, subjects = result
    if not branches:
        return Execution(readings)
    changes = state.publish_branches(branches, subjects=subjects)
    state.turn += 1
    return Execution(
        readings,
        frozenset(
            (k, v) for k, v in changes if not isinstance(k[1], (Removals, Confidence))
        ),
        unresolved=len({p for p, _ in branches}) > 1,
        published=True,
    )
