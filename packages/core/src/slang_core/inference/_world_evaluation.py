"""Evaluate a selected world's continuation without consuming sibling worlds."""

from __future__ import annotations

from slang_core.inference._answers import QueryEvaluation
from slang_core.inference._concept_lookup import ConceptLookup
from slang_core.inference._progress import InferencePhase
from slang_core.inference._updates import Update, WorldUpdates
from slang_core.inference._verification import verify_steps
from slang_core.models.possibility import Worldline
from slang_core.models.relational import ResultKind


class WorldInference:
    def __init__(
        self,
        memory,
        path: Worldline,
        *,
        confidence,
        duplicate,
        fresh,
        comparison,
        parent_search,
    ):
        self.confidence = confidence
        self.duplicate = duplicate
        self.fresh = fresh
        self.path = path
        self.memory = memory.in_world(path)
        self.choices = ConceptLookup(self.memory, fresh=fresh, comparison=comparison)
        self.parent_search = parent_search
        self.updates = None
        self.query = QueryEvaluation(
            self.memory, dict(path.patch), confidence, choices=self.choices
        )
        self.entry = None
        self.has_updates = False
        self.has_outcomes = False
        self.pass_outcome = None
        self.done = False
        self.subjects = set()
        self.verified = set()
        self.checked = set()

    def pass_through(self):
        if self.pass_outcome is None:
            self.pass_outcome = Worldline(self.path, frozenset(), self.path.support)
            yield self.pass_outcome

    @property
    def log_weight(self):
        feedback = self.entry.log_weight if self.entry is not None else None
        return self.path.support.log_weight + (0.0 if feedback is None else feedback)

    def steps(self, entry):
        self.entry = entry
        try:
            yield from entry.prepare_steps()
            for reading in entry.readings:
                if isinstance(reading, InferencePhase):
                    yield reading
                    continue
                if not reading.viable:
                    yield
                    continue
                if reading.result_kind in {ResultKind.QUERY, ResultKind.VERIFY}:
                    yield from self.pass_through()
                    if reading.result_kind is ResultKind.VERIFY:
                        if (
                            yield from verify_steps(
                                self.memory.heap, reading, dict(self.path.patch)
                            )
                        ):
                            self.verified.add(reading)
                        self.checked.add(reading)
                    else:
                        for _ in self.query.add_steps(
                            reading, self.path.support.log_weight
                        ):
                            yield InferencePhase.SEMANTIC
                elif not self.duplicate:
                    if self.updates is None:
                        self.updates = WorldUpdates(
                            self.memory,
                            self.confidence,
                            choices=self.choices,
                            parent_search=self.parent_search,
                        )
                    for event in self.updates.apply(reading):
                        if isinstance(event, Update):
                            self.has_outcomes = True
                            self.has_updates |= (
                                reading.result_kind is ResultKind.STATEMENT
                            )
                            self.subjects.update(event.subjects)
                            yield Worldline(self.path, event.changes, event.support)
                        else:
                            yield event
            if not self.has_outcomes or self.duplicate:
                yield from self.pass_through()
        finally:
            self.done = True
