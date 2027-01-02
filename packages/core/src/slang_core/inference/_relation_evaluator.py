"""Evaluate declared connections and ownership without computing meanings."""

from dataclasses import dataclass, replace

from slang_core.models.memory import OwnershipContext, ownership_patch
from slang_core.models.possibility._interpretation import EvaluatedInterpretation
from slang_core.models.relational import ResultKind
from slang_core.models.relational._formation import Formation


@dataclass(frozen=True)
class _Operand:
    operation: object
    target: object
    meaning: object
    attributes: frozenset[str]
    owned: frozenset[str]

    @property
    def group(self):
        return self.operation, self.target, self.attributes

    def fitness(self, space, **unused):
        return float(self.attributes <= self.owned)


@dataclass(frozen=True)
class Relation:
    """One relational selection; meanings and memories have not been evaluated."""

    formation: Formation
    requirements: tuple[_Operand, ...]
    recognition_log_weight: float = 0.0
    inferred_attributes: frozenset[_Operand] = frozenset()
    ownership_context: OwnershipContext | None = None

    @property
    def log_weight(self):
        return self.formation.log_prior + self.recognition_log_weight


class RelationEvaluator:
    """Reuse ownership of shared formations, never their semantic values."""

    def __init__(self, space, *, heap=None, local=None, subjects=None):
        self.space = space
        self.heap = heap
        self.local = local
        self.context = (
            OwnershipContext(ownership_patch(local.items(), subjects), subjects)
            if local is not None
            else None
        )
        self._definitions = None
        self._owned = {}
        self._axes = {}

    @staticmethod
    def operand_dependencies(node):
        """Only the result operand and predicates determine identity/ownership."""
        indices = set()
        if isinstance(node.shape.result, int):
            indices.add(node.shape.result)
        indices.update(
            op.predicate for op in node.shape.operations if op.predicate is not None
        )
        return tuple(
            node.arguments[i] for i in sorted(indices) if node.arguments[i] is not None
        )

    def operation_axes(self, node, operation=None):
        key = node, operation
        if key in self._axes:
            return self._axes[key]
        axes = set()
        for op in (operation,) if operation is not None else node.shape.operations:
            if op.result_kind is ResultKind.ROLE:
                continue
            if op.attribute is not None:
                axes.add(op.attribute)
            elif op.predicate is not None:
                child = node.arguments[op.predicate]
                if child is not None:
                    axes.update(self.operation_axes(child))
            elif op.result_kind is ResultKind.EXPRESSION:
                axes.update(node.source.concept.attribute_axes(self.space.concepts))
        self._axes[key] = frozenset(axes)
        return self._axes[key]

    def ownership(self, node):
        if self.heap is not None and self.heap.space is not self._definitions:
            self._definitions = self.heap.space
            space = self.heap.space_for(self.local)
            if space is not self.space:
                self.space = space
                self._owned.clear()
                self._axes.clear()
        if node in self._owned:
            return self._owned[node]
        result = node.shape.result
        child = node.arguments[result] if isinstance(result, int) else None
        owned = (
            self.ownership(child)
            if child
            else self.space.concepts[node.head.concept.id].attribute_axes(
                self.space.concepts
            )
        )
        if self.heap is not None:
            owned |= frozenset(
                self.heap.observed_axes(node.head.concept.id, self.local)
            )
        # Arithmetic can change values, but cannot erase a declared field.
        if any(op.result_kind is ResultKind.EXPRESSION for op in node.shape.operations):
            owned |= self.operation_axes(node)
        self._owned[node] = owned
        return owned

    def description(self, node):
        result = node.shape.result
        child = node.arguments[result] if isinstance(result, int) else None
        base = self.description(child) if child else node.head.concept.id
        modifications = tuple(
            (node.source.concept.id, op)
            for op in node.shape.operations
            if op.result_kind is ResultKind.EXPRESSION
        )
        return (base, modifications) if modifications else base

    def requests(self, formations, *, store=None):
        """Yield operand requirements without projecting or scoring candidates."""
        seen = set()

        def visit(node, predicate=False):
            if (node, predicate) in seen:
                return
            seen.add((node, predicate))
            options = store.variants(node) if store is not None else ()
            if options:
                for variant in options:
                    yield from visit(variant, predicate)
                return
            operations = node.shape.operations
            for index, child in enumerate(node.arguments):
                if child is None:
                    continue
                is_predicate = any(op.predicate == index for op in operations)
                yield from visit(child, is_predicate)
                if operations and not predicate and not is_predicate:
                    yield node, child, frozenset()
            if predicate:
                return
            for op in operations:
                if op.result_kind is ResultKind.ROLE:
                    continue
                target = node.shape.result if op.predicate is not None else op.target
                if isinstance(target, int) and (child := node.arguments[target]):
                    yield node, child, self.operation_axes(node, op)

        for formation in formations:
            yield from visit(formation)

    def requirements(self, requests, *, store=None):
        """Resolve the candidates needed by the requested operand comparisons."""
        stream = self.requirement_steps(requests, store=store)
        while True:
            try:
                next(stream)
            except StopIteration as done:
                return done.value

    def requirement_steps(self, requests, *, store=None):
        """Pause between projections; expose requirements only after merging them."""
        requirements = {}
        for node, child, attributes in requests:
            for selected in (
                store.operands(child, type(self)) if store is not None else (child,)
            ):
                meaning = self.description(selected)
                owned = self.ownership(selected)
                key = (
                    node,
                    selected.extent,
                    meaning,
                    owned,
                )
                old = requirements.get(key)
                requirements[key] = _Operand(
                    node.source.key,
                    selected.extent,
                    meaning,
                    attributes | (old.attributes if old else frozenset()),
                    owned,
                )
                yield
        return tuple(requirements.values())

    def inspect(self, formation, *, store=None):
        requirements = self.requirements(
            self.requests((formation,), store=store), store=store
        )
        return Relation(formation, requirements, ownership_context=self.context)


def apply_relation(reading, relation):
    """Freeze the completed relation factor; semantic execution cannot reweight it."""
    return EvaluatedInterpretation.prepare(
        replace(
            reading,
            recognition_log_weight=relation.recognition_log_weight,
            inferred_attributes=frozenset(
                requirement
                for requirement in reading.requirements
                if any(
                    requirement.group == inferred.group
                    for inferred in relation.inferred_attributes
                )
            ),
        ),
        relation.ownership_context,
    )
