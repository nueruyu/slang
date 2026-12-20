"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, replace

from slang_core.memory import Address
from slang_core.relational import ACTIONS, Operation, ResultKind, compose_action
from slang_core.scoring import Comparison
from slang_core.semantic import Composition, Effect, SemanticSpace, TurnProjections

from .slots import Formation


@dataclass(frozen=True)
class Interpretation:
    formation: Formation | None
    effects: tuple[Effect, ...]
    conflicts: frozenset[str]
    comparisons: tuple[Comparison, ...] = ()
    expression: Composition | frozenset[Effect] | None = None
    expectations: tuple[Effect, ...] = ()

    @classmethod
    def of(cls, *effects: Effect) -> "Interpretation":
        conflicts = set()
        checked = _compatible_effects(effects, conflicts)
        return cls(None, checked, frozenset(conflicts))

    @property
    def log_prior(self) -> float:
        return self.formation.log_prior if self.formation else 0.0

    @property
    def result_kind(self) -> ResultKind:
        if any(e.kind == "read" for e in self.effects):
            return ResultKind.QUERY
        return ResultKind.STATEMENT if self.effects else ResultKind.EXPRESSION

    @property
    def viable(self) -> bool:
        return not self.conflicts


@dataclass(frozen=True)
class _Predicate:
    """Fold membership changes independently of whole-attribute replacement."""

    source: tuple[Effect, ...]
    operations: tuple[Operation, ...] = ()

    def apply(self, op: Operation) -> "_Predicate":
        if not op.transforms and not op.attribute:
            return self
        return _Predicate(self.source, (*self.operations, op))

    @property
    def effects(self) -> tuple[Effect, ...]:
        if not self.operations:
            return self.source
        edges = []
        for edge in self.source:
            kind = compose_action(edge.kind, self.operations)
            if kind is None:
                return ()
            axis = next(
                (op.attribute for op in reversed(self.operations) if op.attribute),
                edge.attribute,
            )
            edges.append(replace(edge, kind=kind, attribute=axis))
        return tuple(edges)


def _modifier(
    node: Formation, space: SemanticSpace, target: Address | Composition
) -> _Predicate:
    op = node.source.shape.operation
    return _Predicate(
        tuple(
            Effect(op.action, target, axis, value)
            for axis, value in space.properties(node.source.concept.id)
        )
    )


def _open_predicate(node: Formation, space: SemanticSpace) -> _Predicate:
    op = node.source.shape.operation
    if op is None or op.result_kind is not ResultKind.EXPRESSION:
        return _Predicate(())
    slot = node.shape.result
    if not isinstance(slot, int) or node.arguments[slot] is not None:
        return _Predicate(())
    if op.predicate is None:
        return _modifier(node, space, Composition(frozenset()))
    child = node.arguments[op.predicate]
    return _open_predicate(child, space).apply(op) if child else _Predicate(())


def _properties(node: Formation, space: SemanticSpace) -> frozenset[Effect]:
    edges = _open_predicate(node, space).effects
    if any(e.kind not in ACTIONS or not ACTIONS[e.kind].edits_member for e in edges):
        return frozenset()
    return frozenset(replace(e, target=None) for e in edges)


def interpret_all(items, space: SemanticSpace) -> tuple[Interpretation, ...]:
    results = []
    projections = TurnProjections(space)
    for item in items:
        if item.complete:
            results.append(compile_formation(item, projections))
        elif value := _properties(item, space):
            results.append(Interpretation(item, (), frozenset(), expression=value))
    return tuple(results)


def interpret(item: Formation, space: SemanticSpace) -> Interpretation:
    return compile_formation(item, TurnProjections(space))


def compile_formation(
    item: Formation,
    projections: TurnProjections,
    folded: dict[Formation, Interpretation] | None = None,
    connection=Comparison.connection,
) -> Interpretation:
    if not item.complete:
        raise ValueError("Incomplete formation")
    return _Compiler(projections, folded, connection).compile(item)


def accepts_target(item: Formation) -> bool:
    """Modifiers require a value, even when a read forwards a nominal shape."""
    op = item.shape.operation
    if not op or op.result_kind is not ResultKind.EXPRESSION or op.target is None:
        return True
    child = item.arguments[op.target]
    inner = child.shape.operation if child else None
    return not inner or inner.result_kind not in {
        ResultKind.STATEMENT,
        ResultKind.QUERY,
    }


class _Compiler:
    """Evaluate one formation. Shared subjects are visited once per interpretation."""

    def __init__(
        self,
        projections: TurnProjections,
        folded: dict[Formation, Interpretation] | None,
        connection,
    ):
        self.projections = projections
        self.space = projections.space
        self.folded = folded
        self.connection = connection
        self.comparisons: list[Comparison] = []
        self.expectations = []
        self.conflicts: set[str] = set()
        self.effects: dict[Formation, _Predicate] = {}
        self.terms: dict[Formation, Composition] = {}
        self.statements: set[Formation] = set()

    def compile(self, item: Formation) -> Interpretation:
        self.visit(item)
        result = _compatible_effects(
            tuple(edge for group in self.effects.values() for edge in group.effects),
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
            tuple(self.expectations),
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
            self.comparisons.extend(previous.comparisons)
            return {}
        children = node.arguments
        roles: dict[str, str | Composition] = {}
        op = node.source.shape.operation
        bindings = [
            self.visit(
                child,
                predicate=bool(op and op.predicate == index),
            )
            if child
            else {}
            for index, child in enumerate(children)
        ]
        for slot, child in zip(node.shape.slots, children, strict=True):
            if child is not None:
                self.comparisons.extend(
                    self.connection(
                        self.projections,
                        node.source.concept.id,
                        self.reference(child),
                        slot.weights,
                    )
                )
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
            group = self._direct(node, op, target, roles, bindings)
            if group is None:
                return {}
        self._apply(node, op, group, forwarded, predicate)
        return {}

    def _direct(
        self, node: Formation, op: Operation, target: Formation, roles, bindings
    ) -> _Predicate | None:
        value = None
        if op.result_kind is not ResultKind.QUERY:
            if op.role is not None:
                scope = roles if op.operand is None else bindings[op.operand]
                if op.compare_role and op.compare_role in scope:
                    self.expectations.append(
                        Effect(
                            "read",
                            self.reference(target),
                            op.attribute,
                            scope[op.compare_role],
                        )
                    )
                value = scope.get(op.role)
                if op.role in roles and value is None:
                    self.conflicts.add(op.role)
            elif op.operand is None:
                value = node.source.concept.id
            elif operand := node.arguments[op.operand]:
                value = self.reference(operand)
            if value is None and op.action != "change":
                self.conflicts.add(node.source.concept.id)
                return None
        return _Predicate(
            (
                Effect(
                    "assign" if op.action == "change" else op.action,
                    self.reference(target),
                    op.attribute,
                    value,
                ),
            )
        )

    def _apply(
        self,
        node: Formation,
        op: Operation,
        group: _Predicate,
        forwarded: Formation | None,
        predicate: bool,
    ) -> None:
        edges = group.effects
        if op.compare_on and op.predicate is None:
            for edge in edges:
                self._compare(edge, op.compare_on)

        if not edges or any(
            edge.value is None and edge.kind not in {"read", "assign"} for edge in edges
        ):
            self.conflicts.add(node.source.concept.id)
        elif op.result_kind is ResultKind.EXPRESSION and not predicate:
            for edge in edges:
                if (
                    not accepts_target(node)
                    or forwarded in self.statements
                    or not isinstance(edge.value, str)
                    or edge.kind not in ACTIONS
                    or not ACTIONS[edge.kind].edits_member
                ):
                    self.conflicts.add(edge.attribute)
                else:
                    self.terms[node] = self.terms[node].modified(
                        edge.attribute, edge.value, edge.kind
                    )
        else:
            self.effects[node] = group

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
        member = effect.value if ACTIONS[effect.kind].edits_member else None
        if targets and (member is None or None in targets) and member not in targets:
            conflicts.add(effect.attribute)
        if targets.setdefault(member, effect) != effect:
            conflicts.add(effect.attribute)
    return effects
