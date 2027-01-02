"""Relational choices reference concepts; concepts never contain alternatives."""

from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import ClassVar

from slang_core.models.relational import Shape
from slang_core.models.relational._formation import Formation


@dataclass(frozen=True)
class RelationalChoices:
    alternatives: frozenset[Formation]
    shape: Shape
    exposed: Shape
    extent: frozenset[Hashable]
    complete: ClassVar[bool] = True
    arguments: ClassVar[tuple] = ()
    partitions: frozenset = frozenset()

    def accepted_shapes(self, *, shapes=None, share_target=False):
        return frozenset().union(
            *(
                node.accepted_shapes(shapes=shapes, share_target=share_target)
                for node in self.alternatives
            )
        )

    def accepts(self, required, *, shapes=None, share_target=False):
        return required in self.accepted_shapes(
            shapes=shapes, share_target=share_target
        )

    def _validate(self, shapes, checked):
        return all(node._validate(shapes, checked) for node in self.alternatives)

    def is_valid(self, *, shapes=None):
        return self._validate(shapes, {})

    def has_target(self, target):
        return all(node.has_target(target) for node in self.alternatives)

    def with_target(self, target, *, previous=None, shapes=None):
        variants = frozenset(
            changed
            for node in self.alternatives
            if (changed := node.with_target(target, previous=previous, shapes=shapes))
            is not None
        )
        if not variants:
            return None
        first = next(iter(variants))
        return replace(
            self, alternatives=variants, exposed=first.exposed, extent=first.extent
        )

    @property
    def vacancies(self):
        return iter(())

    def shared_openings(self, side):
        return iter(())


def child_choices(items):
    """Pack closed formations while retaining open connection sites."""
    groups = {}
    for item in items:
        if not item.complete or any(item.vacancies):
            yield item
        else:
            groups.setdefault(
                (
                    item.shape,
                    item.exposed,
                    item.extent,
                    getattr(item, "partitions", frozenset()),
                ),
                set(),
            ).add(item)
    for (shape, exposed, extent, partitions), alternatives in groups.items():
        if len(alternatives) == 1:
            yield next(iter(alternatives))
        else:
            yield RelationalChoices(
                frozenset(alternatives), shape, exposed, extent, partitions
            )


def expand_choices(item, *, order=lambda variants: variants):
    """Materialize selected relational combinations, retaining shared choices."""

    def resolve(node, selected):
        if isinstance(node, RelationalChoices):
            if node in selected:
                yield from resolve(selected[node], selected)
            else:
                for variant in order(node.alternatives):
                    yield from resolve(variant, selected | {node: variant})
            return

        def arguments(index, values, current):
            if index == len(node.arguments):
                args = tuple(values)
                yield (
                    node if args == node.arguments else replace(node, arguments=args),
                    current,
                )
                return
            child = node.arguments[index]
            if child is None:
                yield from arguments(index + 1, [*values, None], current)
            else:
                for value, next_selected in resolve(child, current):
                    yield from arguments(index + 1, [*values, value], next_selected)

        yield from arguments(0, [], selected)

    for resolved, _ in resolve(item, {}):
        yield resolved


def alternatives(node):
    return node.alternatives if isinstance(node, RelationalChoices) else ()
