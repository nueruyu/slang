"""Advance each evaluated world without waiting for sibling interpretations."""

from dataclasses import replace
from math import isclose

from slang_core.common import log_sum_exp
from slang_core.relational import ResultKind

from ._answers import _normalize
from ._continuation import WorldEvaluation
from ._execution import Execution
from ._prepared_source import PreparedSource
from ._progress import EvaluationPhase
from ._verification import VerificationCandidate, verify_steps


class ObservationEvaluation:
    """One input's alternatives, with independent continuations for each world."""

    def __init__(
        self,
        memory,
        source,
        schedule,
        *,
        confidence,
        observation_id,
        following,
        position,
    ):
        self.memory = memory
        self.source = source
        self.schedule = schedule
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
        self.checks = set()
        self.prefix = dict(memory.heap.facts())
        self.outcomes = []
        self.pending = 0
        self.inputs_complete = False
        self.complete = False
        self.kinds = frozenset()
        self.query = False
        self.publishes = False
        self._input_ready = False
        self._input_steps = iter(source.prepare_input())

    def input_prepared(self):
        self._input_ready = True

    def prepare_steps(self):
        while not self._input_ready:
            yield EvaluationPhase.RELATION
            try:
                next(self._input_steps)
            except StopIteration:
                self._input_ready = True

    def entry(self, memory):
        key = self.source.context_key(memory)
        if key not in self.entries:
            self.entries[key] = PreparedSource(self, self.source.in_memory(memory))
        return self.entries[key]

    def refresh(self, *, parents_changed=False):
        """Propagate result-kind precedence along the input sequence once.

        A parent's validity is already known. Reading a result never recursively
        rediscovers the same preceding stages for every answer or world.
        """
        kinds = frozenset(
            kind
            for entry in self.entries.values()
            if entry.active
            for kind in entry.kinds
        )
        query = bool(kinds & {ResultKind.QUERY, ResultKind.VERIFY})
        publishes = (
            ResultKind.STATEMENT in kinds
            and not query
            and not self.duplicate
            and any(parent.has_updates for parent in self.parents if parent.path.valid)
        )
        changed = (kinds, query, publishes) != (self.kinds, self.query, self.publishes)
        self.kinds, self.query, self.publishes = kinds, query, publishes
        if changed or parents_changed:
            validity_changed = False
            for outcome in self.outcomes:
                validity_changed |= outcome.refresh()
            if validity_changed and self.following is not None:
                self.following.refresh(parents_changed=True)

    @property
    def readings(self):
        # An input occurrence is shared across memory worlds, not counted again.
        seen = set()
        rows = []
        for entry in self.entries.values():
            if not entry.active:
                continue
            for index, row in enumerate(entry.items):
                key = index, row
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
        return tuple(rows)

    @property
    def parent_scale(self):
        return log_sum_exp(
            parent.path.log_weight for parent in self.parents if parent.path.valid
        )

    def accept(self, path):
        parent = WorldEvaluation(self, path)
        self.parents.append(parent)
        self.pending += 1
        self.schedule.add(
            parent.steps(), group=self.position, priority=lambda: parent.path.log_weight
        )
        for reading in self.checks:
            self.schedule_check(parent, reading)
        if self.duplicate or self.query:
            parent.pass_through()

    def check(self, reading):
        if reading not in self.checks:
            self.checks.add(reading)
            for parent in self.parents:
                self.schedule_check(parent, reading)

    def schedule_check(self, parent, reading):
        self.pending += 1
        self.schedule.add(
            self.check_steps(parent, reading),
            group=self.position,
            priority=lambda: parent.path.log_weight,
        )

    def check_steps(self, parent, reading):
        try:
            if parent.path.possible and (
                yield from verify_steps(
                    parent.memory.heap, reading, dict(parent.path.world.patch)
                )
            ):
                parent.verified.add(reading)
            parent.checked.add(reading)
        finally:
            self.pending -= 1
            self.maybe_complete()

    def emit(self, outcome):
        self.refresh()
        outcome.refresh()
        self.outcomes.append(outcome)
        if self.following is not None:
            self.following.accept(outcome)

    def pass_through(self):
        for parent in self.parents:
            parent.pass_through()

    def finish_inputs(self):
        self.inputs_complete = True
        self.maybe_complete()

    def maybe_complete(self):
        if self.complete or not self.inputs_complete or self.pending:
            return
        self.complete = True
        self.refresh(parents_changed=True)
        if not self.publishes:
            self.pass_through()
        if self.following is not None:
            self.following.finish_inputs()

    def worlds(self):
        scale = self.parent_scale if self.complete else 0.0
        for outcome in self.outcomes:
            if outcome.valid and (outcome.update or self.publishes):
                yield (
                    outcome.parent.world.patch,
                    outcome.world.changes if outcome.update else frozenset(),
                    replace(
                        outcome.support,
                        log_weight=outcome.log_weight - scale,
                    ),
                )

    def answers(self):
        scale = self.parent_scale if self.complete else 0.0
        for parent in self.parents:
            if parent.path.valid:
                offset = (
                    parent.path.log_weight
                    - parent.path.world.support.log_weight
                    - scale
                )
                for answer in parent.query.answers:
                    yield replace(answer, log_weight=answer.log_weight + offset)

    def verifications(self):
        for reading in self.readings:
            if not reading.viable or reading.result_kind is not ResultKind.VERIFY:
                continue
            checked = [
                parent
                for parent in self.parents
                if parent.path.valid and reading in parent.checked
            ]
            if not checked:
                continue
            scale = log_sum_exp(parent.path.log_weight for parent in checked)
            weight = max(
                (
                    parent.path.log_weight
                    for parent in checked
                    if reading in parent.verified
                ),
                default=float("-inf"),
            )
            yield VerificationCandidate(reading, weight - scale)

    def execution(self):
        readings = self.readings
        viable = [row for row in readings if row.viable]
        if self.query:
            queries = [r for r in viable if r.result_kind is ResultKind.QUERY]
            checks = [r for r in viable if r.result_kind is ResultKind.VERIFY]
            statements = [r for r in viable if r.result_kind is ResultKind.STATEMENT]
            candidates = _normalize(tuple(self.answers()))
            multiple = any(
                len({e for e in r.operations if e.kind == "read"}) > 1 for r in queries
            )
            answer = None
            if (
                candidates
                and not multiple
                and len({c.attribute for c in candidates}) == 1
            ):
                first = candidates[0]
                if all(
                    c.value == first.value or not isclose(first.weight, c.weight)
                    for c in candidates[1:]
                ):
                    answer = first.value
            verification = tuple(row.weight for row in self.verifications())
            return Execution(
                readings,
                query=True,
                candidates=candidates,
                answer=None if checks or statements else answer,
                proposed=tuple(r.operations for r in checks + statements),
                verification=tuple(verification),
            )
        if self.publishes:
            rows = list(self.worlds())
            order = {
                id(parent.path.world.patch): i for i, parent in enumerate(self.parents)
            }
            rows.sort(key=lambda row: order[id(row[0])])
            # The branch views include earlier inputs. Publication may already
            # have moved unanimous preceding changes into the common prefix.
            prefix = dict(self.memory.heap.facts())
            rows = [
                (
                    frozenset(
                        (k, v)
                        for k, v in before
                        if k in self.prefix or k not in prefix or prefix[k] != v
                    ),
                    edit,
                    support,
                )
                for before, edit, support in rows
            ]
            subjects = {
                subject
                for parent in self.parents
                if parent.path.valid
                for subject in parent.subjects
            }
            changes = self.memory.advance(rows, subjects=subjects)
            if self.observation_id is not None:
                self.memory.observation_ids.add(self.observation_id)
            return Execution(
                readings,
                changes,
                unresolved=len({edit for _, edit, _ in rows}) > 1,
                published=True,
            )
        if self.duplicate and ResultKind.STATEMENT in self.kinds:
            return Execution(readings, duplicate=True)
        return Execution(
            readings,
            unresolved=not viable
            or ResultKind.STATEMENT in self.kinds
            or len({r.expression for r in viable}) > 1,
        )
