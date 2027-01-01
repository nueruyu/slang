"""Evaluate a selected world's continuation without consuming sibling worlds."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import TYPE_CHECKING

from slang_core.memory import Worldline
from slang_core.relational import ResultKind

from ._answers import QueryEvaluation
from ._concept_lookup import ConceptLookup
from ._evidence import distribute_support
from ._progress import EvaluationPhase
from ._updates import Allocation, Update, update_steps

if TYPE_CHECKING:
    from ._observation_evaluation import ObservationEvaluation


@dataclass(eq=False)
class WorldOutcome:
    world: Worldline
    parent: "WorldOutcome | None" = None
    owner: WorldEvaluation | None = None
    update: bool = False
    allocations: tuple[Allocation, ...] = ()
    valid: bool = True

    @property
    def log_weight(self):
        return self.world.support.log_weight + fsum(
            allocation.offset for allocation in self.allocations
        )

    @property
    def support(self):
        result = self.world.support
        for allocation in self.allocations:
            result = distribute_support(
                result,
                result.log_weight + allocation.offset,
                sequence=allocation.sequence,
            )
        return result

    def refresh(self):
        previous = self.valid
        if self.owner is not None:
            stage = self.owner.stage
            applicable = (
                not stage.query
                and not stage.duplicate
                and (not stage.complete or stage.publishes)
                if self.update
                else stage.query
                or stage.duplicate
                or (stage.complete and not stage.publishes)
                or (self.owner.done and not self.owner.has_updates and stage.publishes)
            )
            self.valid = self.parent.valid and applicable
        return previous != self.valid

    @property
    def possible(self):
        if self.parent is not None and not self.parent.possible:
            return False
        return self.owner is None or not self.owner.stage.complete or self.valid


class WorldEvaluation:
    def __init__(self, stage: ObservationEvaluation, path: WorldOutcome):
        self.stage = stage
        self.path = path
        self.memory = stage.memory.in_world(path.world)
        self.query = QueryEvaluation(
            self.memory, dict(path.world.patch), stage.confidence
        )
        self.entry = None
        self.has_updates = False
        self.pass_outcome = None
        self.done = False
        self.subjects = set()
        self.verified = set()
        self.checked = set()

    def pass_through(self):
        if self.pass_outcome is None:
            self.pass_outcome = WorldOutcome(
                self.path.world, self.path, self, allocations=self.path.allocations
            )
            self.stage.emit(self.pass_outcome)

    def _readings(self):
        for reading in self.entry.readings:
            if isinstance(reading, EvaluationPhase):
                yield reading
                continue
            if not self.path.possible:
                return
            if reading.viable and reading.result_kind in {
                ResultKind.QUERY,
                ResultKind.VERIFY,
            }:
                self.stage.pass_through()
                if reading.result_kind is ResultKind.QUERY:
                    for _ in self.query.add_steps(
                        reading, self.path.world.support.log_weight
                    ):
                        yield EvaluationPhase.SEMANTIC
            if self.stage.duplicate:
                yield EvaluationPhase.SEMANTIC
            else:
                yield reading

    def steps(self):
        try:
            yield from self.stage.prepare_steps()
            self.entry = self.stage.entry(self.memory)
            self.entry.parents.append(self)
            self.stage.refresh()
            yield from self.entry.prepare_steps()
            updates = update_steps(
                self.memory,
                self._readings(),
                self.stage.confidence,
                choices=ConceptLookup(self.memory, fresh=self.stage.fresh),
            )
            try:
                for event in updates:
                    if isinstance(event, Update):
                        self.has_updates = True
                        self.subjects.update(event.subjects)
                        self.stage.emit(
                            WorldOutcome(
                                Worldline(
                                    self.path.world, event.changes, event.support
                                ),
                                self.path,
                                self,
                                True,
                                (*self.path.allocations, event.allocation),
                            )
                        )
                        yield
                    else:
                        yield event
            finally:
                updates.close()
            if not self.has_updates or self.stage.duplicate:
                self.pass_through()
        finally:
            self.done = True
            self.stage.refresh(parents_changed=True)
            self.stage.pending -= 1
            self.stage.maybe_complete()
