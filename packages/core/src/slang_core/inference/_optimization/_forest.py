"""Shared relational storage with dependency-scoped operand projection."""

from dataclasses import replace
from heapq import heappop, heappush
from itertools import count

from .._choices import alternatives, expand_choices
from .._possibilities import PossibilitySearch, PossibilityStore


class FormationStore(PossibilityStore):
    def __init__(self, formations):
        self._roots = tuple(formations)
        self._operands = {}

    @property
    def roots(self):
        return self._roots

    def variants(self, node):
        return tuple(alternatives(node))

    def operands(self, node, dependencies):
        return iter(
            dict.fromkeys(value for value, _ in self._project(node, dependencies))
        )

    def _project(self, node, dependencies):
        key = node, dependencies
        if key not in self._operands:
            self._operands[key] = tuple(self._project_options(node, dependencies))
        return self._operands[key]

    def _project_options(self, node, dependencies):
        variants = self.variants(node)
        if variants:
            for variant in variants:
                for value, selected in self._project(variant, dependencies):
                    yield value, selected | {node: variant}
            return

        def walk(pending, replacements, selected):
            if not pending:
                args = tuple(replacements.get(c, c) for c in node.arguments)
                yield (
                    node if args == node.arguments else replace(node, arguments=args),
                    selected,
                )
                return
            child, *rest = pending
            for value, choices in self._project(child, dependencies):
                if all(
                    key not in selected or selected[key] == val
                    for key, val in choices.items()
                ):
                    yield from walk(
                        rest, replacements | {child: value}, selected | choices
                    )

        yield from walk(list(dict.fromkeys(dependencies(node))), {}, {})


class FormationSearch(PossibilitySearch):
    def __init__(self, store):
        self.store = store

    def explore(self, evaluator, weights):
        def relations(root):
            for selected in expand_choices(root):
                yield from weights.weigh(evaluator.inspect(selected))

        roots = iter(self.store.roots)
        pending = []
        sequence = count()

        def offer(stream):
            relation = next(stream, None)
            if relation is not None:
                heappush(
                    pending, (-relation.log_weight, next(sequence), relation, stream)
                )

        # Discover one additional root per result, instead of touching every
        # root before the first result. Rank only the available frontier.
        exhausted = False
        while pending or not exhausted:
            root = next(roots, None)
            exhausted = root is None
            if root is not None:
                offer(relations(root))
            if pending:
                _, _, relation, stream = heappop(pending)
                yield relation
                offer(stream)
