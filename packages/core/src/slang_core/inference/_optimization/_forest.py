"""Shared relational storage with dependency-scoped operand projection."""

from collections import defaultdict, deque
from dataclasses import replace
from heapq import heappop, heappush
from itertools import count

from slang_core.possibility import Alternatives
from slang_core.relational import ResultKind

from .._choices import alternatives, expand_choices
from .._possibilities import PossibilitySearch, PossibilityStore
from .._progress import EvaluationPhase
from .._recognition import concept_nodes
from .._relations import RelationEvaluator


class FormationStore(PossibilityStore):
    def __init__(self, formations):
        self._roots = tuple(formations)
        self._operands = {}
        self._requirements = {}
        self._concepts = defaultdict(list)
        self._concept_index = Alternatives(self._index_concepts())
        self._recognition_evidence = {}

    @property
    def roots(self):
        return self._roots

    def variants(self, node):
        return tuple(alternatives(node))

    def operands(self, node, dependencies):
        seen = set()
        for value, _ in self._project(node, dependencies):
            if value not in seen:
                seen.add(value)
                yield value

    def requirements(self, evaluator, group):
        if evaluator not in self._requirements:
            self._requirements[evaluator] = _OperandIndex(self, evaluator)
        return self._requirements[evaluator].requirements(group)

    def recognition_candidates(self, extent):
        nodes = (
            self._concepts[extent]
            if self._concept_index.complete
            else self._concept_index
        )
        for node in nodes:
            if node.extent != extent:
                yield None
                continue
            for projected, selected in self._project(
                node, self._recognition_dependencies
            ):
                yield self._representative(projected, dict(selected))

    def _recognition_dependencies(self, node):
        required = set(RelationEvaluator.operand_dependencies(node))
        required.update(
            child
            for child in node.arguments
            if child is not None and self._has_recognition_evidence(child)
        )
        return tuple(
            child for child in dict.fromkeys(node.arguments) if child in required
        )

    def _has_recognition_evidence(self, node):
        if node not in self._recognition_evidence:
            variants = self.variants(node)
            if variants:
                result = any(self._has_recognition_evidence(v) for v in variants)
            else:
                result = (
                    node.source.novel
                    or any(
                        op.result_kind is not ResultKind.ROLE
                        for op in node.shape.operations
                    )
                    or any(
                        self._has_recognition_evidence(child)
                        for child in node.arguments
                        if child is not None
                    )
                )
            self._recognition_evidence[node] = result
        return self._recognition_evidence[node]

    def _representative(self, node, selected):
        variants = self.variants(node)
        if variants:
            if node not in selected:
                selected[node] = variants[0]
            return self._representative(selected[node], selected)
        args = tuple(
            self._representative(child, selected) if child is not None else None
            for child in node.arguments
        )
        return node if args == node.arguments else replace(node, arguments=args)

    def _index_concepts(self):
        for node in concept_nodes(self.roots, variants=self.variants):
            self._concepts[node.extent].append(node)
            yield node

    def _project(self, node, dependencies):
        key = node, dependencies
        if key not in self._operands:
            self._operands[key] = Alternatives(
                self._project_options(node, dependencies)
            )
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


class _OperandIndex:
    """Resolve a requested operation/operand scope, not the whole input."""

    def __init__(self, store, evaluator):
        self.store = store
        self.evaluator = evaluator
        self.requests = defaultdict(list)
        self.resolved = {}
        for request in evaluator.requests(store.roots, variants=store.variants):
            node, child, _ = request
            self.requests[node.source.key, child.extent].append(request)

    def requirements(self, group):
        scope = group[:2]
        if scope not in self.resolved:
            self.resolved[scope] = yield from self.evaluator.requirement_steps(
                self.requests[scope],
                operands=lambda node: self.store.operands(
                    node, self.evaluator.operand_dependencies
                ),
            )
        yield from (r for r in self.resolved[scope] if r.group == group)


class FormationSearch(PossibilitySearch):
    def __init__(self, store):
        self.store = store

    def explore(self, evaluator, weights):
        scopes = {}

        def relations(root):
            for selected in expand_choices(root, order=ordered):
                yield from weights.weigh_steps(evaluator.inspect(selected))

        def scope(root):
            if root not in scopes:
                sizes = [
                    len(child.extent)
                    for _, child, _ in evaluator.requests(
                        (root,), variants=self.store.variants
                    )
                ]
                scopes[root] = max(sizes, default=0), len(sizes)
            return scopes[root]

        def ordered(variants):
            return sorted(variants, key=scope)

        roots = iter(ordered(self.store.roots))
        active = deque()
        pending = []
        sequence = count()
        finished = object()

        def advance(stream):
            relation = next(stream, finished)
            if relation is None:
                active.append(stream)
                yield EvaluationPhase.RELATION
            elif relation is not finished:
                heappush(
                    pending, (-relation.log_weight, next(sequence), relation, stream)
                )

        # Advance one comparison at a time so a pending maximum cannot block
        # independent interpretations. Rank only completed weights.
        exhausted = False
        while pending or active or not exhausted:
            if not exhausted:
                root = next(roots, None)
                exhausted = root is None
                if root is not None:
                    yield from advance(iter(relations(root)))
            if active:
                yield from advance(active.popleft())
            if pending:
                _, _, relation, stream = heappop(pending)
                yield relation
                yield from advance(stream)
