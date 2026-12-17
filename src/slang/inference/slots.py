"""Experimental, read-only composition for one lexical interpretation."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from slang.memory import Knowledge
from slang.semantic import Concept, SemanticSpace

from ._result import Prediction

__all__ = ["AxisContribution", "Occurrence", "SlotBinding", "slot_bindings"]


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

    @property
    def targets(self) -> tuple[Occurrence, ...] | None:
        if len(self.candidates) != self.source.concept.slot_count:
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


def slot_bindings(
    knowledge: Knowledge, prediction: Prediction
) -> tuple[SlotBinding, ...]:
    """Reuse complete temporal matches. Never join different assignments."""
    lexical = knowledge.lexicon.concept_ids
    observed = {
        item.position: Occurrence(item.position, knowledge.concepts[item.concept_id])
        for item in prediction.interpretations
        if item.concept_id in lexical
    }
    neighbors: dict[int, set[int]] = defaultdict(set)
    for item in prediction.interpretations:
        if not item.connects:
            continue
        path = (*item.cue_positions, item.position)
        for left, right in zip(path, path[1:]):
            if left in observed and right in observed:
                neighbors[left].add(right)
                neighbors[right].add(left)

    return tuple(
        SlotBinding(source, tuple(observed[i] for i in sorted(neighbors[pos])))
        for pos, source in sorted(observed.items())
        if source.concept.slot_count
    )
