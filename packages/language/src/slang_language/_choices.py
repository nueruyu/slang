"""Relational choices reference concepts; concepts never contain alternatives."""

from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import ClassVar

from slang_core.inference.slots import Formation
from slang_core.possibility import combinations
from slang_core.relational import Shape


@dataclass(frozen=True)
class RelationalChoices:
    alternatives: frozenset[Formation]
    shape: Shape
    exposed: Shape
    extent: frozenset[Hashable]
    complete: ClassVar[bool] = True
    arguments: ClassVar[tuple] = ()
    partitions: ClassVar[frozenset] = frozenset()

    @property
    def vacancies(self):
        return iter(())

    def shared_openings(self, side):
        return iter(())


def child_choices(items):
    """Pack interchangeable closed leaves while retaining open connection sites."""
    groups = {}
    for item in items:
        if item.shape.slots:
            yield item
        else:
            groups.setdefault((item.shape, item.exposed, item.extent), set()).add(item)
    for (shape, exposed, extent), alternatives in groups.items():
        if len(alternatives) == 1:
            yield next(iter(alternatives))
        else:
            yield RelationalChoices(frozenset(alternatives), shape, exposed, extent)


def expand_choices(item):
    """Materialize selected relational combinations, retaining shared choices."""
    # A shared target must select the same leaf everywhere it occurs.
    choices = {}

    def collect(node):
        if isinstance(node, RelationalChoices):
            choices.setdefault(node, node.alternatives)
        else:
            for child in node.arguments:
                if child is not None:
                    collect(child)

    collect(item)
    keys = tuple(choices)

    def select(node, selected):
        if isinstance(node, RelationalChoices):
            return selected[node]
        arguments = tuple(
            select(child, selected) if child is not None else None
            for child in node.arguments
        )
        return (
            node if arguments == node.arguments else replace(node, arguments=arguments)
        )

    for values in combinations(choices.values()):
        yield select(item, dict(zip(keys, values, strict=True)))


def alternatives(node):
    return node.alternatives if isinstance(node, RelationalChoices) else ()
