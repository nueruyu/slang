"""Project shape constraints into the existing ordered alignment kernel."""

from collections.abc import Iterable, Iterator

from slang.semantic import Concept, Shape, Slot

from ._pattern import TemporalElement, TemporalLink, TemporalSequence, distinct_patterns


def _element(slot: Slot) -> TemporalElement:
    assert slot.requires is not None
    return TemporalElement(slot.requires, slot.importance)


def _paths(shape: Shape) -> Iterator[TemporalSequence]:
    if shape.anchor is not None:
        head = TemporalElement(shape.anchor)
        for index, slot in enumerate(shape.slots):
            if slot.requires is None or slot.side == "either":
                continue
            target = _element(slot)
            elements = (target, head) if slot.side == "before" else (head, target)
            yield TemporalSequence(
                f"{shape.id}/{index}",
                shape.depth,
                elements,
                (TemporalLink(slot.weight),),
            )
    elif len(shape.slots) >= 2 and all(
        s.side == "after" and s.requires is not None for s in shape.slots
    ):
        yield TemporalSequence(
            shape.id,
            shape.depth,
            tuple(_element(s) for s in shape.slots),
            tuple(TemporalLink(s.weight) for s in shape.slots[1:]),
        )


def slot_paths(concepts: Iterable[Concept]) -> tuple[TemporalSequence, ...]:
    """Multiple senses sharing a shape contribute the same evidence once."""
    shapes = {c.shape.id: c.shape for c in concepts}
    return distinct_patterns(
        tuple(path for shape in shapes.values() for path in _paths(shape))
    )
