from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Protocol

from slang_core.models.possibility import alternatives, child_choices
from slang_core.models.relational import Shape, Slot
from slang_core.models.relational._formation import Formation, Occurrence

from slang_language.models._grammar import Knowledge


@dataclass(frozen=True, eq=False)
class _TextFormation(Formation):
    # Different contiguous partitions can bind exactly the same arguments.
    # Preserve their span splits without duplicating an executable tree.
    partitions: frozenset[tuple[int, int, int]] = field(
        default_factory=frozenset, compare=False, repr=False
    )

    def openings(self, side: str) -> Iterator[tuple[int, Slot]]:
        for index, slot in enumerate(self.shape.slots):
            if (child := self.arguments[index]) is not None:
                if (
                    slot.relation == side
                    and slot.share_target
                    and _waiting_for_content(child)
                ):
                    break
                continue
            if slot.relation in (side, "either"):
                yield index, slot
                if slot.relation == side and (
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
            if arg and slot.share_target and slot.relation in (side, "either"):
                for path, opening in arg.shared_openings(side):
                    yield (i, *path), opening


def _waiting_for_content(node):
    """A shared target cannot skip still-unfilled preceding operands."""
    if node.complete:
        return False
    for i, (slot, child) in enumerate(
        zip(node.shape.slots, node.arguments, strict=True)
    ):
        if i == node.shape.result:
            continue
        if child is None:
            if not slot.optional:
                return True
        elif slot.share_target:
            if _waiting_for_content(child):
                return True
        elif not child.complete:
            return True
    return False


def _lineage(shape: Shape | None) -> Iterator[str]:
    while shape is not None:
        yield shape.id
        shape = shape.parent


class CandidateSearch(Protocol):
    def candidates(
        self, shape: str, *, share_target: bool = False
    ) -> Iterable[Formation]: ...


class ExhaustiveSearch:
    def __init__(self, items, *, shapes=None):
        self.items = items

    def candidates(self, shape, *, share_target=False):
        return self.items


class _Cell:
    def __init__(
        self,
        items: set[Formation],
        search: Callable[[frozenset[Formation]], CandidateSearch],
        *,
        pack=True,
        shapes=None,
    ):
        self.shapes = shapes
        self.items = frozenset(items)
        self.search = search(
            frozenset(child_choices(self.items)) if pack else self.items,
            shapes=shapes,
        )

    def join(
        self, other: _Cell, side: str
    ) -> Iterator[tuple[Formation, Formation, Formation]]:
        for item in self.items:
            for i, slot in item.openings(side):
                for candidate in other.search.candidates(
                    slot.shape, share_target=slot.share_target
                ):
                    children = (
                        alternatives(candidate) or (candidate,)
                        if slot.share_target
                        else (candidate,)
                    )
                    for child in children:
                        if result := item.bind(i, child, shapes=self.shapes):
                            yield result, item, child
            if not any(item.arguments):
                continue
            for path, slot in item.shared_openings(side):
                if len(path) > 1:
                    for child in other.search.candidates(
                        slot.shape, share_target=slot.share_target
                    ):
                        if result := item.bind_path(path, child, shapes=self.shapes):
                            yield result, item, child


class SlotChart:
    """Reuse earlier spans when a token arrives. Never seed an empty span."""

    formation_type = _TextFormation

    def __init__(
        self, knowledge: Knowledge, search=ExhaustiveSearch, *, concepts=None, pack=True
    ):
        self._pack = pack
        self._search = search
        self._knowledge = knowledge
        self._cells: dict[tuple[int, int], _Cell] = {}
        self._end = 0
        self._implicit = knowledge.implicit_bindings
        self._concepts = concepts
        self._words = []

    def update_knowledge(self, knowledge):
        self._knowledge = knowledge
        self._implicit = knowledge.implicit_bindings

    def _seed(
        self,
        key: str,
        position: int | None,
        prior: float = 1.0,
        override: Shape | None = None,
        novel: bool = False,
    ) -> Formation:
        concept = self._knowledge.concepts[key]
        shape = override or self._knowledge.bindings.get(key, Shape("default"))
        output = (
            self._knowledge.shapes[shape.result]
            if isinstance(shape.result, str)
            else shape
        )
        return self.formation_type(
            Occurrence(position, concept, shape, prior, novel=novel),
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
                    result = self._seed(key, None).bind(
                        i, child, shapes=self._knowledge.shapes
                    )
                    if result is not None and result not in items:
                        items.add(result)
                        pending.append((result, used | {key}))
        return _Cell(
            self._compact(items),
            self._search,
            pack=self._pack,
            shapes=self._knowledge.shapes,
        )

    def _compact(self, items: set[Formation]) -> set[Formation]:
        return items

    def add(self, word: str) -> frozenset[Formation]:
        for _ in self.add_steps(word):
            pass
        return self.formations

    @property
    def formations(self):
        cell = self._cells.get((0, self._end))
        return cell.items if cell else frozenset()

    def add_steps(self, word: str):
        """Retain chart work across budget boundaries without semantic evaluation."""
        self._words.append(word)
        end = self._end = self._end + 1
        seeds = {
            self._seed(sense.concept_id, end - 1, sense.prior, sense.shape, sense.novel)
            for sense in self._knowledge.lexicon.lookup(word)
        }
        if self._concepts is not None:
            seeds.update(self._concepts(tuple(self._words[-1:]), end - 1, end))
        self._cells[end - 1, end] = self._close(seeds)
        for start in range(end - 2, -1, -1):
            partitions = defaultdict(set)
            for split in range(start + 1, end):
                left, right = self._cells[start, split], self._cells[split, end]
                if not left.items or not right.items:
                    continue
                for results in (left.join(right, "after"), right.join(left, "before")):
                    for result, parent, child in results:
                        yield
                        paths = partitions[result]
                        paths.update(parent.partitions)
                        paths.update(child.partitions)
                        if any(slot.share_target for slot in parent.shape.slots):
                            paths.add((start, split, end))
            items = {
                replace(item, partitions=frozenset(paths)) if paths else item
                for item, paths in partitions.items()
            }
            if self._concepts is not None:
                items.update(self._concepts(tuple(self._words[start:end]), start, end))
            self._cells[start, end] = self._close(items)
        yield

    @property
    def spans(self):
        return {span: cell.items for span, cell in self._cells.items()}
