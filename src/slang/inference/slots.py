"""Read-only, contiguous composition of lexical and unspoken concepts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from slang.memory import Knowledge
from slang.semantic import Binding, Concept, SemanticSpace, Shape, Slot

__all__ = ["AxisContribution", "Formation", "Occurrence", "SlotChart"]


@dataclass(frozen=True)
class Occurrence:
    position: int | None
    concept: Concept = field(hash=False)
    binding: Binding = Binding()


@dataclass(frozen=True)
class AxisContribution:
    targets: tuple[Occurrence, ...]
    axis: str
    source: Occurrence
    weight: float


@dataclass(frozen=True)
class Formation:
    source: Occurrence
    arguments: tuple[Formation | None, ...]
    output: Shape = field(hash=False)

    def __hash__(self) -> int:
        return hash((self.source.concept.id, self.source.position, self.arguments))

    @property
    def shape(self) -> Shape:
        return self.source.binding.shape

    @property
    def complete(self) -> bool:
        return all(
            slot.optional if child is None else child.complete
            for slot, child in zip(self.shape.slots, self.arguments, strict=True)
        )

    @property
    def vacancies(self) -> Iterator[tuple[int, ...]]:
        for index, child in enumerate(self.arguments):
            if child is None:
                yield (index,)
            else:
                for path in child.vacancies:
                    yield (index, *path)

    @property
    def head(self) -> Occurrence:
        target = self.shape.result
        if isinstance(target, int) and (child := self.arguments[target]):
            return child.head
        return self.source

    @property
    def exposed(self) -> Shape:
        target = self.shape.result
        if isinstance(target, int) and (child := self.arguments[target]):
            return child.exposed
        return self.output

    def openings(self, side: str) -> Iterator[tuple[int, Slot]]:
        for index, slot in enumerate(self.shape.slots):
            if self.arguments[index] is not None:
                continue
            if slot.side in (side, "either"):
                yield index, slot
                if slot.side == side and (
                    not slot.optional or self.shape.slots.count(slot) > 1
                ):
                    break

    def bind(self, index: int, child: Formation) -> Formation | None:
        if self.arguments[index] is not None:
            return None
        slot = self.shape.slots[index]
        if slot.shape is None or not child.exposed.accepts(slot.shape):
            return None
        args = list(self.arguments)
        args[index] = child
        # A predicate argument can share the outer predicate's result target.
        target = self.shape.result
        if isinstance(target, int) and (subject := args[target]):
            for i, arg in enumerate(args):
                if not self.shape.slots[i].share_target or arg is None:
                    continue
                inner = arg.shape.result
                if isinstance(inner, int) and arg.arguments[inner] not in (
                    None,
                    subject,
                ):
                    return None
                if isinstance(inner, int) and arg.arguments[inner] is None:
                    args[i] = arg.bind(inner, subject)
                    if args[i] is None:
                        return None
        return replace(self, arguments=tuple(args))

    def contributions(
        self, space: SemanticSpace, *, exclude_roots: frozenset[str]
    ) -> Iterator[AxisContribution]:
        if self.complete:
            yield from self._effects(space, exclude_roots, set())

    def _effects(
        self, space: SemanticSpace, exclude_roots: frozenset[str], seen: set[Formation]
    ) -> Iterator[AxisContribution]:
        if self in seen or not self.arguments:
            return
        seen.add(self)
        children = tuple(arg for arg in self.arguments if arg is not None)
        for child in children:
            yield from child._effects(space, exclude_roots, seen)
        vector = space.without_branches(self.source.concept.vector, exclude_roots)
        for axis, weight in vector.coordinates.items():
            yield AxisContribution(
                tuple(a.head for a in children), axis, self.source, weight
            )


def _lineage(shape: Shape | None) -> Iterator[str]:
    while shape is not None:
        yield shape.id
        shape = shape.parent


class _Cell:
    def __init__(self, items: set[Formation]):
        self.items = frozenset(items)
        self.by_shape = defaultdict(list)
        for item in items:
            for name in _lineage(item.exposed):
                self.by_shape[name].append(item)

    def join(self, other: _Cell, side: str) -> Iterator[Formation]:
        for item in self.items:
            for i, slot in item.openings(side):
                for child in other.by_shape.get(slot.shape, ()):
                    if result := item.bind(i, child):
                        yield result


class SlotChart:
    """Reuse earlier spans when a token arrives. Never seed an empty span."""

    def __init__(self, knowledge: Knowledge):
        self._knowledge = knowledge
        self._cells: dict[tuple[int, int], _Cell] = {}
        self._end = 0
        self._implicit = defaultdict(list)
        for key in (
            knowledge.concepts.keys()
            - knowledge.lexicon.concept_ids
            - knowledge.symbols.ids
        ):
            seed = self._seed(key, None)
            for i, slot in enumerate(seed.shape.slots):
                if i == 0 or slot not in seed.shape.slots[:i]:
                    self._implicit[slot.shape].append((seed, i))

    def _seed(self, key: str, position: int | None) -> Formation:
        concept = self._knowledge.concepts[key]
        binding = self._knowledge.bindings.get(key, Binding())
        shape = binding.shape
        output = (
            self._knowledge.space.shapes[shape.result]
            if isinstance(shape.result, str)
            else shape
        )
        return Formation(
            Occurrence(position, concept, binding), (None,) * shape.slot_count, output
        )

    def _close(self, items: set[Formation]) -> _Cell:
        pending = [(item, frozenset()) for item in items]
        while pending:
            child, used = pending.pop()
            for name in _lineage(child.exposed):
                for seed, i in self._implicit.get(name, ()):
                    key = seed.source.concept.id
                    if key in used:
                        continue
                    result = seed.bind(i, child)
                    if result is not None and result not in items:
                        items.add(result)
                        pending.append((result, used | {key}))
        return _Cell(items)

    def add(self, word: str) -> frozenset[Formation]:
        end = self._end = self._end + 1
        self._cells[end - 1, end] = self._close(
            {
                self._seed(sense.concept_id, end - 1)
                for sense in self._knowledge.lexicon.lookup(word)
            }
        )
        for start in range(end - 2, -1, -1):
            items = set()
            for split in range(start + 1, end):
                left, right = self._cells[start, split], self._cells[split, end]
                items.update(left.join(right, "after"))
                items.update(right.join(left, "before"))
            self._cells[start, end] = self._close(items)
        return self._cells[0, end].items
