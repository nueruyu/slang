"""Read-only, contiguous composition of lexical and unspoken concepts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import fsum, log

from slang.memory import Knowledge
from slang.semantic import Binding, Concept, Shape, Slot

__all__ = ["Formation", "Occurrence", "SlotChart"]


@dataclass(frozen=True)
class Occurrence:
    position: int | None
    concept: Concept = field(hash=False)
    binding: Binding = Binding()
    prior: float = 1.0


@dataclass(frozen=True)
class Formation:
    source: Occurrence
    arguments: tuple[Formation | None, ...]
    output: Shape = field(hash=False)

    # Different contiguous partitions can bind exactly the same arguments.
    # Preserve their span splits without duplicating an executable tree.
    partitions: frozenset[tuple[int, int, int]] = field(
        default_factory=frozenset, compare=False, repr=False
    )
    packed_log_prior: float | None = field(default=None, compare=False, repr=False)
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        key = (self.source.concept.id, self.source.position, self.arguments)
        object.__setattr__(self, "_hash", hash(key))

    def __hash__(self) -> int:
        return self._hash

    @cached_property
    def log_prior(self) -> float:
        """Each observed token contributes once, even with a shared subject."""
        seen = set()

        def terms(node):
            position = node.source.position
            if position is not None:
                if position in seen:
                    return
                seen.add(position)
            if node.packed_log_prior is not None:
                yield node.packed_log_prior
                return
            if position is not None:
                yield log(node.source.prior)
            for child in node.arguments:
                if child is not None:
                    yield from terms(child)

        return fsum(terms(self))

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

    def shared_openings(self, side: str) -> Iterator[tuple[tuple[int, ...], Slot]]:
        """Expose an unfilled predicate through a chain sharing an open target."""
        target = self.shape.result
        if not isinstance(target, int) or self.arguments[target] is not None:
            return
        for index, slot in self.openings(side):
            if slot.share_target:
                yield (index,), slot
        for i, arg in enumerate(self.arguments):
            slot = self.shape.slots[i]
            if arg and slot.share_target and slot.side in (side, "either"):
                for path, opening in arg.shared_openings(side):
                    yield (i, *path), opening

    def bind_path(self, path: tuple[int, ...], child: Formation) -> Formation | None:
        index = path[0]
        if len(path) == 1:
            return self.bind(index, child)
        inner = self.arguments[index].bind_path(path[1:], child)
        if inner is None or not inner.exposed.accepts(self.shape.slots[index].shape):
            return None
        return replace(
            self,
            arguments=self.arguments[:index] + (inner,) + self.arguments[index + 1 :],
        )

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

    def join(
        self, other: _Cell, side: str
    ) -> Iterator[tuple[Formation, Formation, Formation]]:
        for item in self.items:
            for i, slot in item.openings(side):
                for child in other.by_shape.get(slot.shape, ()):
                    if result := item.bind(i, child):
                        yield result, item, child
            if not any(item.arguments):
                continue
            for path, slot in item.shared_openings(side):
                if len(path) > 1:
                    for child in other.by_shape.get(slot.shape, ()):
                        if result := item.bind_path(path, child):
                            yield result, item, child


class SlotChart:
    """Reuse earlier spans when a token arrives. Never seed an empty span."""

    def __init__(self, knowledge: Knowledge):
        self._knowledge = knowledge
        self._cells: dict[tuple[int, int], _Cell] = {}
        self._end = 0
        self._implicit = knowledge.implicit_bindings

    def _seed(self, key: str, position: int | None, prior: float = 1.0) -> Formation:
        concept = self._knowledge.concepts[key]
        binding = self._knowledge.bindings.get(key, Binding())
        shape = binding.shape
        output = (
            self._knowledge.space.shapes[shape.result]
            if isinstance(shape.result, str)
            else shape
        )
        return Formation(
            Occurrence(position, concept, binding, prior),
            (None,) * shape.slot_count,
            output,
        )

    def _close(self, items: set[Formation]) -> _Cell:
        pending = [(item, frozenset()) for item in items]
        while pending:
            child, used = pending.pop()
            for name in _lineage(child.exposed):
                for key, i in self._implicit.get(name, ()):
                    if key in used:
                        continue
                    result = self._seed(key, None).bind(i, child)
                    if result is not None and result not in items:
                        items.add(result)
                        pending.append((result, used | {key}))
        return _Cell(self._compact(items))

    def _compact(self, items: set[Formation]) -> set[Formation]:
        return items

    def add(self, word: str) -> frozenset[Formation]:
        end = self._end = self._end + 1
        self._cells[end - 1, end] = self._close(
            {
                self._seed(sense.concept_id, end - 1, sense.prior)
                for sense in self._knowledge.lexicon.lookup(word)
            }
        )
        for start in range(end - 2, -1, -1):
            partitions = defaultdict(set)
            for split in range(start + 1, end):
                left, right = self._cells[start, split], self._cells[split, end]
                if not left.items or not right.items:
                    continue
                for results in (left.join(right, "after"), right.join(left, "before")):
                    for result, parent, child in results:
                        paths = partitions[result]
                        paths.update(parent.partitions)
                        paths.update(child.partitions)
                        if any(slot.share_target for slot in parent.shape.slots):
                            paths.add((start, split, end))
            items = {
                replace(item, partitions=frozenset(paths)) if paths else item
                for item, paths in partitions.items()
            }
            self._cells[start, end] = self._close(items)
        return self._cells[0, end].items
