"""Compositions of observed and inferred concepts."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import fsum, log

from slang_core.models.relational._shape import Shape
from slang_core.models.semantic import Concept

__all__ = ["Formation", "Occurrence"]


@dataclass(frozen=True)
class Occurrence:
    key: Hashable | None
    concept: Concept = field(hash=False)
    shape: Shape = Shape("default")
    prior: float = 1.0
    extent: frozenset[Hashable] = frozenset()
    novel: bool = False


@dataclass(frozen=True)
class Formation:
    source: Occurrence
    arguments: tuple[Formation | None, ...]
    output: Shape = field(hash=False)

    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        key = (self.source.concept.id, self.source.key, self.arguments)
        object.__setattr__(self, "_hash", hash(key))

    def __hash__(self) -> int:
        return self._hash

    @cached_property
    def extent(self):
        positions = self.source.extent or (
            frozenset({self.source.key}) if self.source.key is not None else frozenset()
        )
        return positions.union(*(c.extent for c in self.arguments if c is not None))

    @cached_property
    def log_prior(self) -> float:
        return fsum(self._prior_terms(set()))

    def _prior_terms(self, seen):
        key = self.source.key
        if key is not None:
            if key in seen:
                return
            seen.add(key)
            yield log(self.source.prior)
        for child in self.arguments:
            if child is not None:
                yield from child._prior_terms(seen)

    @property
    def shape(self) -> Shape:
        return self.source.shape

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

    def accepted_shapes(
        self,
        *,
        shapes: Mapping[str, Shape] | None = None,
        share_target: bool = False,
    ) -> frozenset[str]:
        """Possible connection shapes, before target compatibility is checked."""
        target = self.shape.result
        if share_target and isinstance(target, int):
            return self.output.accepted_shapes
        names = self.exposed.accepted_shapes
        if self.complete or not isinstance(target, int):
            return names
        child = self.arguments[target]
        if child is not None:
            return names | child.accepted_shapes(shapes=shapes)
        promised = self.shape.slots[target].shape
        if promised is None:
            return names
        return names | (
            shapes[promised].accepted_shapes
            if shapes is not None and promised in shapes
            else frozenset({promised})
        )

    def accepts(
        self,
        required: str,
        *,
        shapes: Mapping[str, Shape] | None = None,
        share_target: bool = False,
    ) -> bool:
        return required in self.accepted_shapes(
            shapes=shapes, share_target=share_target
        )

    def _connection_valid(self, index, child, shapes):
        slot = self.shape.slots[index]
        if slot.shape is None:
            return False
        inner = child.shape.result
        if slot.share_target and isinstance(inner, int):
            # Shared application retains the child's operation contract even
            # after its exposed result becomes the target's shape.
            subject = self.arguments[self.shape.result]
            return child.accepts(slot.shape, shapes=shapes, share_target=True) and (
                subject is None or child.has_target(subject)
            )
        return child.accepts(slot.shape, shapes=shapes)

    def is_valid(self, *, shapes: Mapping[str, Shape] | None = None) -> bool:
        """Validate present connections without replaying their construction."""
        return self._validate(shapes, {})

    def _validate(self, shapes, checked):
        if self in checked:
            return checked[self]
        valid = len(self.arguments) == self.shape.slot_count and all(
            child is None
            or (
                child._validate(shapes, checked)
                and self._connection_valid(index, child, shapes)
            )
            for index, child in enumerate(self.arguments)
        )
        checked[self] = valid
        return valid

    def bind(
        self, index: int, child: Formation, *, shapes: Mapping[str, Shape] | None = None
    ) -> Formation | None:
        """Connect an empty slot; pending results remain eligible."""
        if self.arguments[index] is not None:
            return None
        return self._with_argument(index, child, shapes)

    def replace_argument(
        self, index: int, child: Formation, *, shapes: Mapping[str, Shape] | None = None
    ) -> Formation | None:
        """Replace an operand and propagate its shared target consistently."""
        if self.arguments[index] is None:
            return None
        return self._with_argument(index, child, shapes)

    def _with_argument(self, index, child, shapes):
        args = list(self.arguments)
        args[index] = child
        target = self.shape.result
        if isinstance(target, int) and (subject := args[target]) is not None:
            for i, arg in enumerate(args):
                if not self.shape.slots[i].share_target or arg is None:
                    continue
                args[i] = arg.with_target(
                    subject,
                    previous=self.arguments[target] if index == target else None,
                    shapes=shapes,
                )
                if args[i] is None:
                    return None
        result = replace(self, arguments=tuple(args))
        return result if result.is_valid(shapes=shapes) else None

    def has_target(self, target):
        index = self.shape.result
        return not isinstance(index, int) or self.arguments[index] == target

    def with_target(self, target, *, previous=None, shapes=None):
        """Supply or replace the shared target without changing other operands."""
        index = self.shape.result
        if not isinstance(index, int) or self.arguments[index] == target:
            return self
        if self.arguments[index] is None:
            return self.bind(index, target, shapes=shapes)
        if self.arguments[index] == previous:
            return self.replace_argument(index, target, shapes=shapes)
        return None

    def bind_path(
        self,
        path: tuple[int, ...],
        child: Formation,
        *,
        shapes: Mapping[str, Shape] | None = None,
    ) -> Formation | None:
        """Complete a nested slot using the same connection and replacement rules."""
        index = path[0]
        if len(path) == 1:
            return self.bind(index, child, shapes=shapes)
        current = self.arguments[index]
        if current is None:
            return None
        inner = current.bind_path(path[1:], child, shapes=shapes)
        return (
            None
            if inner is None
            else self.replace_argument(index, inner, shapes=shapes)
        )
