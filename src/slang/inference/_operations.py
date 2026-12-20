"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, replace

from slang.memory import Address
from slang.scoring import Comparison
from slang.semantic import (
    Composition,
    Operation,
    Property,
    ResultKind,
    SemanticSpace,
    TurnProjections,
)

from .slots import Formation


@dataclass(frozen=True)
class Effect:
    kind: str
    target: Address | Composition
    attribute: str
    value: Address | Composition | None = None

    @property
    def key(self) -> tuple[Address | Composition, str]:
        return self.target, self.attribute


@dataclass(frozen=True)
class Interpretation:
    formation: Formation
    effects: tuple[Effect, ...]
    conflicts: frozenset[str]
    comparisons: tuple[Comparison, ...] = ()
    expression: Composition | frozenset[Property] | None = None

    @property
    def viable(self) -> bool:
        return not self.conflicts


@dataclass(frozen=True)
class _Predicate:
    """Compose dictionary action transitions before lowering to primitives."""

    effects: tuple[Effect, ...]

    def apply(self, op: Operation) -> "_Predicate":
        if not op.transforms and not op.attribute:
            return self
        edges = []
        for edge in self.effects:
            action = op.transform(edge.kind)
            if action is None:
                return _Predicate(())
            edges.append(
                replace(edge, kind=action, attribute=op.attribute or edge.attribute)
            )
        return _Predicate(tuple(edges))


def _lower(effect: Effect) -> Effect:
    primitive, _, _ = effect.kind.partition(".")
    return replace(effect, kind=primitive) if primitive != effect.kind else effect


def _modifier(
    node: Formation, space: SemanticSpace, target: Address | Composition
) -> _Predicate:
    op = node.source.binding.operation
    return _Predicate(
        tuple(
            Effect(op.action, target, axis, value)
            for axis, value in space.properties(node.source.concept.id)
        )
    )


def _open_predicate(node: Formation, space: SemanticSpace) -> _Predicate:
    op = node.source.binding.operation
    if op is None or op.result_kind is not ResultKind.EXPRESSION:
        return _Predicate(())
    slot = node.shape.result
    if not isinstance(slot, int) or node.arguments[slot] is not None:
        return _Predicate(())
    if op.predicate is None:
        return _modifier(node, space, Composition(frozenset()))
    child = node.arguments[op.predicate]
    return _open_predicate(child, space).apply(op) if child else _Predicate(())


def _properties(node: Formation, space: SemanticSpace) -> frozenset[Property]:
    edges = tuple(map(_lower, _open_predicate(node, space).effects))
    if any(e.kind not in {"include", "remove"} for e in edges):
        return frozenset()
    return frozenset(Property(e.attribute, e.value, e.kind) for e in edges)


def interpret_all(items, space: SemanticSpace) -> tuple[Interpretation, ...]:
    results = []
    projections = TurnProjections(space)
    for item in items:
        if item.complete:
            results.append(_interpret(item, projections))
        elif value := _properties(item, space):
            results.append(Interpretation(item, (), frozenset(), expression=value))
    return tuple(results)


def interpret(item: Formation, space: SemanticSpace) -> Interpretation:
    return _interpret(item, TurnProjections(space))


def _interpret(
    item: Formation,
    projections: TurnProjections,
    folded: dict[Formation, Interpretation] | None = None,
) -> Interpretation:
    if not item.complete:
        raise ValueError("Incomplete formation")
    return _Compiler(projections, folded).compile(item)


class _Compiler:
    """Evaluate one formation. Shared subjects are visited once per interpretation."""

    def __init__(
        self,
        projections: TurnProjections,
        folded: dict[Formation, Interpretation] | None,
    ):
        self.projections = projections
        self.space = projections.space
        self.folded = folded
        self.comparisons: list[Comparison] = []
        self.conflicts: set[str] = set()
        self.effects: dict[Formation, _Predicate] = {}
        self.terms: dict[Formation, Composition] = {}
        self.statements: set[Formation] = set()

    def compile(self, item: Formation) -> Interpretation:
        self.visit(item)
        result = _compatible_effects(
            tuple(
                _lower(edge)
                for group in self.effects.values()
                for edge in group.effects
            ),
            self.conflicts,
        )
        return Interpretation(
            item,
            result,
            frozenset(self.conflicts),
            tuple(self.comparisons),
            self.terms[item]
            if not result and item not in self.statements and not self.conflicts
            else None,
        )

    def reference(self, node: Formation) -> str | Composition:
        term = self.terms[node]
        return term if term.changes else node.head.concept.id

    def visit(
        self, node: Formation, *, predicate: bool = False
    ) -> dict[str, str | Composition]:
        if node in self.terms:
            return {}
        if self.folded and not predicate and node in self.folded:
            previous = self.folded[node]
            assert isinstance(previous.expression, Composition)
            self.terms[node] = previous.expression
            return {}
        children = node.arguments
        roles: dict[str, str | Composition] = {}
        op = node.source.binding.operation
        bindings = [
            self.visit(
                child,
                predicate=bool(op and op.predicate == index),
            )
            if child
            else {}
            for index, child in enumerate(children)
        ]
        result = node.shape.result
        forwarded = children[result] if isinstance(result, int) else None
        self.terms[node] = (
            self.terms[forwarded]
            if forwarded
            else Composition(frozenset({node.head.concept.id}))
        )
        if forwarded in self.statements or (
            op and op.result_kind in {ResultKind.STATEMENT, ResultKind.QUERY}
        ):
            self.statements.add(node)
        for bound in bindings:
            for key, value in bound.items():
                if key in roles:
                    self.conflicts.add(key)
                roles[key] = value
        if op is None:
            return roles
        if op.result_kind is ResultKind.ROLE:
            operand = children[op.operand]
            if operand:
                roles[op.role] = self.reference(operand)
            return roles

        if op.predicate is not None:
            operand = self.effects.pop(children[op.predicate], _Predicate(()))
            group = operand.apply(op)
            if op.compare_on:
                for edge in operand.effects:
                    self._compare(edge, op.compare_on)
        elif op.result_kind is ResultKind.EXPRESSION:
            target = children[op.target]
            if target is None:
                return roles
            group = _modifier(node, self.space, self.reference(target))
        else:
            target = children[op.target]
            if target is None:
                return roles
            value = None
            if op.result_kind is not ResultKind.QUERY:
                if op.role is not None:
                    scope = roles if op.operand is None else bindings[op.operand]
                    value = scope.get(op.role)
                    if op.role in roles and value is None:
                        self.conflicts.add(op.role)
                elif op.operand is None:
                    value = node.source.concept.id
                elif operand := children[op.operand]:
                    value = self.reference(operand)
                if value is None and not op.clear_on_missing:
                    self.conflicts.add(node.source.concept.id)
                    return {}
            group = _Predicate(
                (Effect(op.action, self.reference(target), op.attribute, value),)
            )

        edges = group.effects

        if not edges or any(
            edge.value is None and edge.kind not in {"read", "assign"} for edge in edges
        ):
            self.conflicts.add(node.source.concept.id)
        elif op.result_kind is ResultKind.EXPRESSION and not predicate:
            for edge in map(_lower, edges):
                if (
                    forwarded in self.statements
                    or not isinstance(edge.value, str)
                    or edge.kind not in {"include", "remove"}
                ):
                    self.conflicts.add(edge.attribute)
                else:
                    self.terms[node] = self.terms[node].modified(
                        edge.attribute, edge.value, edge.kind
                    )
        else:
            self.effects[node] = group
        return {}

    def _compare(self, edge: Effect, axis: str) -> None:
        if isinstance(edge.target, (str, Composition)) and isinstance(
            edge.value, (str, Composition)
        ):
            comparison = Comparison.compare(
                self.projections, edge.target, edge.value, axis
            )
            if comparison is not None:
                self.comparisons.append(comparison)


def _compatible_effects(
    effects: tuple[Effect, ...], conflicts: set[str]
) -> tuple[Effect, ...]:
    """Simultaneous writes must agree regardless of traversal order."""
    writes = {}
    for effect in effects:
        if effect.kind == "read":
            continue
        # A whole-axis write overlaps every member. Set operations
        # modify only one member, independently of the others.
        targets = writes.setdefault(effect.key, {})
        member = effect.value if effect.kind in {"include", "remove"} else None
        if targets and (member is None or None in targets) and member not in targets:
            conflicts.add(effect.attribute)
        if targets.setdefault(member, effect) != effect:
            conflicts.add(effect.attribute)
    return effects
