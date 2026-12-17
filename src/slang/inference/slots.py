"""Experimental, read-only composition for one lexical interpretation."""

from collections.abc import Iterator
from dataclasses import dataclass

from slang.memory import Knowledge
from slang.possibility import compatible_attachments
from slang.semantic import Concept, SemanticSpace

from ._result import InterpretationTrace, Prediction

__all__ = ["AxisContribution", "Occurrence", "SlotBinding", "slot_interpretations"]


@dataclass(frozen=True)
class Occurrence:
    position: int
    concept: Concept


@dataclass(frozen=True)
class AxisContribution:
    """A local value on one target or an ordered relation across targets."""

    targets: tuple[Occurrence, ...]
    axis: str
    source: Occurrence
    weight: float


@dataclass(frozen=True)
class SlotBinding:
    """Adjacent occurrences in the matched graph, in observation order."""

    source: Occurrence
    candidates: tuple[Occurrence, ...]
    capacity: int
    matches: tuple[InterpretationTrace, ...] = ()

    @property
    def targets(self) -> tuple[Occurrence, ...] | None:
        if len(self.candidates) != self.capacity:
            return None
        return self.candidates

    def contributions(
        self, space: SemanticSpace, *, exclude_roots: frozenset[str]
    ) -> Iterator[AxisContribution]:
        targets = self.targets
        if targets is None:
            return
        vector = space.without_branches(self.source.concept.vector, exclude_roots)
        for axis, weight in vector.coordinates.items():
            yield AxisContribution(targets, axis, self.source, weight)


def slot_interpretations(
    knowledge: Knowledge, prediction: Prediction
) -> Iterator[tuple[SlotBinding, ...]]:
    """Reuse complete temporal matches. Never join different assignments."""
    lexical = knowledge.lexicon.concept_ids
    observed = {
        item.position: Occurrence(item.position, knowledge.concepts[item.concept_id])
        for item in prediction.interpretations
        if item.concept_id in lexical
    }
    capacities = {
        pos: count
        for pos, occurrence in observed.items()
        if (count := knowledge.space.slot_counts[occurrence.concept.id])
    }
    if not capacities:
        return

    matches = []
    for item in prediction.interpretations:
        if not item.connects:
            continue
        path = (*item.cue_positions, item.position)
        attachments = frozenset(
            (source, target)
            for left, right in zip(path, path[1:])
            for source, target in ((left, right), (right, left))
            if source in capacities and target in observed
        )
        if attachments:
            matches.append((item, attachments))

    groups = tuple(group for _, group in matches)
    for edges in compatible_attachments(groups, capacities):
        ordered = sorted(edges)
        yield tuple(
            SlotBinding(
                observed[pos],
                tuple(observed[t] for s, t in ordered if s == pos),
                capacities[pos],
                tuple(
                    item
                    for item, group in matches
                    if group <= edges and any(s == pos for s, _ in group)
                ),
            )
            for pos in sorted(capacities)
        )
