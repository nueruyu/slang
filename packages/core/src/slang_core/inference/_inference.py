"""Budgeted relation exploration followed by resumable meaning evaluation."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from heapq import nlargest
from time import monotonic

from slang_core.inference._budget import SearchBudget
from slang_core.inference._execution import AnswerCandidate, Execution, Observation
from slang_core.inference._observation import ObservationInference
from slang_core.inference._progress import InferencePhase
from slang_core.inference._verification import VerificationCandidate
from slang_core.models.memory import Memory, Patch, Support, Worldline
from slang_core.models.memory._storage import ConceptStore
from slang_core.models.possibility._interpretation import Interpretation

from ._concept_lookup import StoredConceptComparison
from ._parents import ParentSearch
from ._progress import PhaseWork, PreparationWork, SearchSchedule
from ._publication import publish
from ._result_selection import select_result
from ._source import InterpretationStream, ObservationSource


@dataclass(frozen=True)
class WorldCandidate:
    before: Patch
    changes: Patch
    support: Support

    @property
    def log_weight(self):
        return self.support.log_weight

    @property
    def facts(self):
        return frozenset((dict(self.before) | dict(self.changes)).items())


@dataclass(frozen=True)
class InferenceResult:
    relation_complete: bool
    meaning_complete: bool
    readings: tuple[Interpretation, ...]
    execution: Execution | None
    worlds: tuple[WorldCandidate, ...] = ()
    heap: ConceptStore | None = None
    answers: tuple[AnswerCandidate, ...] = ()
    weights_complete: bool = False
    verifications: tuple[VerificationCandidate, ...] = ()
    steps: int = 0


class Inference:
    """One resumable input sequence with branch-local continuations."""

    def __init__(
        self,
        memory: Memory,
        sources: Iterable[ObservationSource],
        *,
        schedule: type[SearchSchedule],
        streams: type[InterpretationStream],
        comparison: type[StoredConceptComparison],
        parent_search: type[ParentSearch],
        work: type[PreparationWork],
        phase_work: type[PhaseWork],
        confidence=1.0,
        observation_id=None,
    ):
        Observation((), confidence, observation_id)
        self.memory = memory
        self._confidence = confidence
        self._observation_id = observation_id
        self._sources = iter(sources)
        self.source = next(self._sources)
        self.executions = []
        self._stages = []
        self._schedule = schedule()
        self._streams = streams
        self._comparison = comparison
        self._parent_search = parent_search
        self._closed = False
        self._finished = False
        self._memory_revision = memory.revision
        self._memory_facts = memory.heap.facts()
        self._relations = work(self._prepare())
        self._meanings = phase_work(self._run())

    def _prepare(self):
        sources = [self.source]
        for source in self._sources:
            sources.append(source)
            yield
        following = None
        stages = []
        for index, source in reversed(tuple(enumerate(sources))):
            identity = self._observation_id
            if identity is not None and index:
                identity = f"{identity}:{index}"
            following = ObservationInference(
                self.memory,
                source,
                self._schedule,
                self._streams,
                self._comparison,
                self._parent_search,
                confidence=self._confidence,
                observation_id=identity,
                following=following,
                position=index,
            )
            stages.append(following)
        self._stages = list(reversed(stages))
        yield from self.source.prepare_input()
        self._stages[0].input_prepared()

    def _seed(self):
        for patch, support in self.memory.parents():
            yield InferencePhase.SEMANTIC
            self._stages[0].accept(Worldline(None, patch, support))
            yield
        self._stages[0].finish_inputs()

    def _run(self):
        with self.memory.heap.temporary():
            try:
                self._schedule.add(self._seed(), group=-1)
                yield from self._schedule.steps()
                for index, stage in enumerate(self._stages):
                    self._publish(stage)
                    if index + 1 < len(self._stages):
                        yield
                self._finished = True
            finally:
                self._schedule.close()

    def _publish(self, stage):
        published, changes, unresolved = publish(stage)
        result = select_result(
            stage.readings,
            stage.answers(),
            stage.verifications(),
            published=published,
            changes=changes,
            unresolved=unresolved,
            duplicate=stage.duplicate,
        )
        self.executions.append(replace(result, exhaustive=stage.complete))
        self._memory_revision = self.memory.revision
        self._memory_facts = self.memory.heap.facts()

    @property
    def steps(self):
        return self._relations.steps + self._meanings.steps

    def run(self, budget=SearchBudget(), *, limit=None, clock=monotonic):
        deadline = (
            None if budget.total_seconds is None else clock() + budget.total_seconds
        )
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("Result limit must be a nonnegative integer")
        if self._closed:
            raise ValueError("Inference is closed")
        if not self._finished and (
            self.memory.revision != self._memory_revision
            or self.memory.heap.facts() != self._memory_facts
        ):
            raise ValueError("Memory changed while this observation was pending")
        remaining = [budget.relation_seconds, budget.meaning_seconds]
        steps_left = budget.max_steps
        if not self._relations.complete:
            before_steps = self._relations.steps
            started = clock() if remaining[0] is not None else None
            seconds = remaining[0]
            if deadline is not None:
                available = max(0, deadline - clock())
                seconds = available if seconds is None else min(seconds, available)
            self._relations.run(seconds, clock=clock, max_steps=steps_left)
            if steps_left is not None:
                steps_left -= self._relations.steps - before_steps
            if started is not None:
                remaining[0] = max(0, remaining[0] - (clock() - started))
            if not self._relations.complete:
                return self._result(limit)
        self._meanings.run(
            remaining, clock=clock, deadline=deadline, max_steps=steps_left
        )
        return self._result(limit)

    def finish(self, budget=SearchBudget(), *, clock=monotonic):
        """Finalize evaluated candidates, even when exploration has work left."""
        try:
            self.run(budget, limit=0, clock=clock)
            # Publish while temporary concepts still exist. Closing cancels the
            # remaining work and releases unretained concepts, not these worlds.
            for stage in self._stages[len(self.executions) :]:
                self._publish(stage)
            return (
                self.executions[-1]
                if self.executions
                else Execution((), unresolved=True, exhaustive=False)
            )
        finally:
            self.close()

    def _result(self, limit=None):
        def ranked(items, weight):
            if limit is None:
                return sorted(items, key=weight, reverse=True)
            return nlargest(limit, items, key=weight)

        stage = self._stages[-1] if self._stages else None
        rows = ranked(stage.worlds() if stage else (), lambda row: row[2].log_weight)
        answers = ranked(
            stage.answers() if stage else (), lambda answer: answer.log_weight
        )
        checks = ranked(
            stage.verifications() if stage else (), lambda row: row.log_weight
        )
        return InferenceResult(
            self._relations.complete,
            self._finished,
            stage.readings if stage else (),
            self.executions[-1] if self._finished else None,
            tuple(WorldCandidate(*row) for row in rows),
            self.memory.heap.snapshot() if rows or answers or checks else None,
            tuple(answers),
            bool(stage and stage.complete),
            tuple(checks),
            self.steps,
        )

    def close(self):
        self._relations.close()
        self._meanings.close()
        self._schedule.close()
        self._closed = True
