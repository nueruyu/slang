"""Advance each evaluated world without waiting for sibling interpretations."""

from dataclasses import replace

from slang_core.inference._progress import InferencePhase
from slang_core.inference._result import VerificationCandidate
from slang_core.inference._world_evaluation import WorldInference
from slang_core.models.common import log_sum_exp
from slang_core.models.possibility import Worldline
from slang_core.models.relational import ResultKind


class ObservationInference:
    """One input's alternatives, with independent continuations for each world."""

    def __init__(
        self,
        memory,
        source,
        schedule,
        streams,
        comparison,
        parent_search,
        *,
        confidence,
        observation_id,
        following,
        position,
    ):
        self.memory = memory
        self.source = source
        self.schedule = schedule
        self.streams = streams
        self.comparison = comparison
        self.parent_search = parent_search
        self.confidence = confidence
        self.observation_id = observation_id
        self.following = following
        self.position = position
        self.duplicate = (
            observation_id is not None and observation_id in memory.observation_ids
        )
        self.parents = []
        self.entries = {}
        self.fresh = {}
        self.prefix = dict(memory.heap.facts())
        self.outcomes = []
        self.pending = 0
        self.inputs_complete = False
        self.complete = False
        self._input_ready = False
        self._input_steps = iter(source.prepare_input())

    def input_prepared(self):
        self._input_ready = True

    def prepare_steps(self):
        while not self._input_ready:
            yield InferencePhase.RELATION
            try:
                next(self._input_steps)
            except StopIteration:
                self._input_ready = True

    def entry(self, memory):
        key = self.source.context_key(memory)
        if key not in self.entries:
            self.entries[key] = self.streams(self.source.in_memory(memory))
        return self.entries[key]

    @property
    def readings(self):
        # An input occurrence is shared across memory worlds, not counted again.
        seen = set()
        rows = []
        for entry in self.entries.values():
            for index, row in enumerate(entry.items):
                key = index, row
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
        return tuple(rows)

    @property
    def parent_scale(self):
        return log_sum_exp(parent.path.support.log_weight for parent in self.parents)

    def accept(self, path):
        parent = WorldInference(
            self.memory,
            path,
            confidence=self.confidence,
            duplicate=self.duplicate,
            fresh=self.fresh,
            comparison=self.comparison,
            parent_search=self.parent_search,
        )
        self.parents.append(parent)
        self.pending += 1
        self.schedule.add(self.advance(parent), group=self.position, priority=parent)

    def advance(self, parent):
        try:
            yield from self.prepare_steps()
            entry = self.entry(parent.memory)
            for event in parent.steps(entry):
                if isinstance(event, Worldline):
                    self.emit(event)
                    yield
                else:
                    yield event
        finally:
            self.pending -= 1
            self.maybe_complete()

    def emit(self, outcome):
        self.outcomes.append(outcome)
        if self.following is not None:
            self.following.accept(outcome)

    def finish_inputs(self):
        self.inputs_complete = True
        self.maybe_complete()

    def maybe_complete(self):
        if self.complete or not self.inputs_complete or self.pending:
            return
        self.complete = True
        if self.following is not None:
            self.following.finish_inputs()

    def worlds(self):
        scale = self.parent_scale if self.complete else 0.0
        for outcome in self.outcomes:
            if outcome.parent is not None:
                yield (
                    outcome.parent.patch,
                    outcome.changes,
                    replace(
                        outcome.support,
                        log_weight=outcome.support.log_weight - scale,
                    ),
                )

    def answers(self):
        scale = self.parent_scale if self.complete else 0.0
        for parent in self.parents:
            for answer in parent.query.answers:
                yield replace(answer, log_weight=answer.log_weight - scale)

    def verifications(self):
        for reading in self.readings:
            if not reading.viable or reading.result_kind is not ResultKind.VERIFY:
                continue
            checked = [parent for parent in self.parents if reading in parent.checked]
            if not checked:
                continue
            scale = log_sum_exp(parent.path.support.log_weight for parent in checked)
            weight = max(
                (
                    parent.path.support.log_weight
                    for parent in checked
                    if reading in parent.verified
                ),
                default=float("-inf"),
            )
            yield VerificationCandidate(reading, weight - scale)
