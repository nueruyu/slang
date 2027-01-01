"""Compositions of observed and inferred concepts."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import fsum, log

from slang_core.relational import Shape
from slang_core.semantic import Concept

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
    def operand_key(self):
        """Identify the local choice, excluding choices inside its operands."""
        result = self.shape.result
        if not self.shape.operations and isinstance(result, int):
            child = self.arguments[result]
            if child is not None:
                return child.operand_key
        return (
            self.source.key,
            self.source.concept.id,
            self.shape,
            tuple(
                child.extent if child is not None else None for child in self.arguments
            ),
        )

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
