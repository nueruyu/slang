"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, field, replace

from slang_core.common import substitute, variables
from slang_core.memory import Address
from slang_core.relational import Operation, ResultKind
from slang_core.scoring import Comparison
from slang_core.semantic import (
    Composition,
    Effect,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    evaluate,
)

from ._effects import _compatible_effects
from .slots import Formation


@dataclass(frozen=True)
class Interpretation:
    formation: Formation | None
    effects: tuple[Effect, ...]
    conflicts: frozenset[str]
    comparisons: tuple[Comparison, ...] = ()
    expression: Composition | frozenset[Effect] | None = None
    expectations: tuple[Effect, ...] = ()

    verifying: bool = field(default=False, kw_only=True)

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
        if self.verifying:
            return ResultKind.VERIFY
        if any(e.kind == "read" for e in self.effects):
            return ResultKind.QUERY
        return ResultKind.STATEMENT if self.effects else ResultKind.EXPRESSION

    @property
    def viable(self) -> bool:
        return not self.conflicts


def _compose(edge, operations):
    """Fold operand transforms before applying the surrounding slot expression."""
    action = edge.kind
    operand = "input"
    scope = action
    for op in operations:
        if op.action is None:
            continue
        if action == "read" or edge.value is None:
            return None
        if op.transform is None:
            scope = op.action
            action = substitute(scope, input=operand)
            continue
        # A predicate describes a signed address. Evaluate its transform
        # on the selected component, without touching the owning field.
        expr = substitute(op.transform, input=operand)
        (value,) = evaluate(expr, input=SemanticVector({edge.attribute: 1}))
        factor = value.coordinates.get(edge.attribute, 0)
        operand = "input" if factor == 1 else ("multiply", "input", factor)
        action = scope if operand == "input" else substitute(op.action, input=operand)
    return action


@dataclass(frozen=True)
class _Predicate:
    """Compose nested operators on the selected operand before binding a field."""

    source: tuple[Effect, ...]
    operations: tuple[Operation, ...] = ()

    def apply(self, op: Operation) -> "_Predicate":
        if op.action is None and not op.attribute:
            return self
        return _Predicate(self.source, (*self.operations, op))

    @property
    def effects(self) -> tuple[Effect, ...]:
        if not self.operations:
            return self.source
        edges = []
        for edge in self.source:
            kind = _compose(edge, self.operations)
            if kind is None:
                return ()
            axis = next(
                (op.attribute for op in reversed(self.operations) if op.attribute),
                edge.attribute,
            )
            edges.append(replace(edge, kind=kind, attribute=axis))
        return tuple(edges)


def _modifier(
    node: Formation, space: SemanticSpace, target: Address | Composition, op: Operation
) -> _Predicate:
    return _Predicate(
        tuple(
            Effect(op.action, target, axis, value)
            for axis, value in space.properties(node.source.concept.id)
        )
    )


def _open_predicate(node: Formation, space: SemanticSpace) -> _Predicate:
    op = next(
        (op for op in node.shape.operations if op.result_kind is ResultKind.EXPRESSION),
        None,
    )
    if op is None:
        return _Predicate(())
    slot = node.shape.result
    if not isinstance(slot, int) or node.arguments[slot] is not None:
        return _Predicate(())
    if op.predicate is None:
        return _modifier(node, space, Composition(frozenset()), op)
    child = node.arguments[op.predicate]
    return _open_predicate(child, space).apply(op) if child else _Predicate(())


def _properties(node: Formation, space: SemanticSpace) -> frozenset[Effect]:
    edges = _open_predicate(node, space).effects
    if any(not e.modifies_field for e in edges):
        return frozenset()
    return frozenset(replace(e, target=None) for e in edges)


def interpret_all(items, space: SemanticSpace) -> tuple[Interpretation, ...]:
    results = []
    projections = TurnProjections(space)
    for item in items:
        if item.complete:
            results.extend(compile_formation(item, projections))
        elif value := _properties(item, space):
            results.append(Interpretation(item, (), frozenset(), expression=value))
    return tuple(results)


def interpret(item: Formation, space: SemanticSpace) -> Interpretation:
    """Require a single reading. Use interpret_all for ambiguous formations."""
    (reading,) = compile_formation(item, TurnProjections(space))
    return reading


def compile_formation(
    item: Formation,
    projections: TurnProjections,
) -> tuple[Interpretation, ...]:
    if not item.complete:
        raise ValueError("Incomplete formation")
    paths = [{}]
    results = []
    while paths:
        compiler = _Compiler(projections, choices=paths.pop())
        results.append(compiler.compile(item))
        paths.extend(compiler.alternatives)
    return tuple(results)


def accepts_target(item: Formation) -> bool:
    """Modifiers require a value, even when a read forwards a nominal shape."""
    for op in item.shape.operations:
        if op.result_kind is ResultKind.EXPRESSION and op.target is not None:
            child = item.arguments[op.target]
            if child and any(
                inner.result_kind in {ResultKind.STATEMENT, ResultKind.QUERY}
                for inner in child.shape.operations
            ):
                return False
    return True


class _Compiler:
    """Evaluate one formation. Shared subjects are visited once per interpretation."""

    def __init__(
        self,
        projections: TurnProjections,
        connection=Comparison.connection,
        *,
        choices,
    ):
        self.choices = choices
        self.alternatives = []
        self.projections = projections
        self.space = projections.space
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
        children = node.arguments
        roles: dict[str, str | Composition] = {}
        operations = node.shape.operations
        bindings = [
            self.visit(
                child,
                predicate=any(op.predicate == index for op in operations),
            )
            if child
            else {}
            for index, child in enumerate(children)
        ]
        result = node.shape.result
        for index, (slot, child) in enumerate(
            zip(node.shape.slots, children, strict=True)
        ):
            # Forwarding an operand unchanged supplies no additional evidence.
            if child is not None and (operations or slot.weights or index != result):
                self.comparisons.extend(
                    self.connection(
                        self.projections,
                        node.source.concept.id,
                        self.reference(child),
                        slot.weights,
                    )
                )
        forwarded = children[result] if isinstance(result, int) else None
        self.terms[node] = (
            self.terms[forwarded]
            if forwarded
            else Composition(frozenset({node.head.concept.id}))
        )
        if forwarded in self.statements or (
            any(
                op.result_kind in {ResultKind.STATEMENT, ResultKind.QUERY}
                for op in operations
            )
        ):
            self.statements.add(node)
        for bound in bindings:
            for key, value in bound.items():
                if key in roles:
                    self.conflicts.add(key)
                roles[key] = value
        for op in operations:
            if op.result_kind is ResultKind.ROLE:
                if operand := children[op.operand]:
                    if op.role in roles:
                        self.conflicts.add(op.role)
                    roles[op.role] = self.reference(operand)
        for slot in node.shape.slots:
            op = slot.effect
            if op and op.result_kind is not ResultKind.ROLE:
                self._emit(
                    node, op, slot.optional, roles, bindings, forwarded, predicate
                )
        return (
            roles
            if not operations
            or any(op.result_kind is ResultKind.ROLE for op in operations)
            else {}
        )

    def _emit(self, node, op, optional, roles, bindings, forwarded, predicate):
        children = node.arguments
        if op.predicate is not None:
            operand = self.effects.pop(children[op.predicate], _Predicate(()))
            group = operand.apply(op)
            if op.compare_on:
                for edge in operand.effects:
                    self._compare(edge, op.compare_on)
        elif op.result_kind is ResultKind.EXPRESSION:
            target = children[op.target]
            if target is None:
                return
            group = _modifier(node, self.space, self.reference(target), op)
        else:
            target = children[op.target]
            if target is None:
                return
            group = self._direct(node, op, target, roles, bindings, optional)
            if group is None:
                return
        self._apply(node, op, group, forwarded, predicate)
        return

    def _direct(
        self,
        node: Formation,
        op: Operation,
        target: Formation,
        roles,
        bindings,
        optional,
    ) -> _Predicate | None:
        value = None
        if op.result_kind is not ResultKind.QUERY and variables(op.action) & {
            "input",
            "right",
        }:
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
            if value is None and not (optional and op.role and op.role not in roles):
                if optional or op.role in self.conflicts:
                    return None
                self.conflicts.add(node.source.concept.id)
                return None
        return _Predicate(
            (
                Effect(
                    op.action,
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
            edge.value is None
            and edge.kind not in {"read", "input"}
            and variables(edge.kind) & {"input", "right"}
            for edge in edges
        ):
            self.conflicts.add(node.source.concept.id)
        elif op.result_kind is ResultKind.EXPRESSION and not predicate:
            for edge in edges:
                if (
                    not accepts_target(node)
                    or forwarded in self.statements
                    or not isinstance(edge.value, str)
                    or not edge.modifies_field
                ):
                    self.conflicts.add(edge.attribute)
                else:
                    self._modify(node, edge)
        else:
            previous = self.effects.get(node)
            self.effects[node] = (
                group
                if previous is None
                else _Predicate((*previous.effects, *group.effects))
            )
        return

    def _modify(self, node, edge):
        # Replay the formation for each choice so comparisons, queries and
        # subsequent predicates all see the same construction.
        term = self.terms[node]
        key = node.head, edge.attribute, edge.value
        outcomes = tuple(
            term.modifications(
                edge.attribute, edge.value, edge.kind, concepts=self.space.concepts
            )
        )
        if len(outcomes) > 1 and key not in self.choices:
            self.alternatives.extend(
                self.choices | {key: i} for i in range(1, len(outcomes))
            )
            self.choices[key] = 0
        self.terms[node] = (
            outcomes[0] if len(outcomes) == 1 else outcomes[self.choices[key]]
        )

    def _compare(self, edge: Effect, axis: str) -> None:
        if isinstance(edge.target, (str, Composition)) and isinstance(
            edge.value, (str, Composition)
        ):
            self.comparisons.extend(
                self.connection(
                    self.projections, edge.target, edge.value, ((axis, 1.0),)
                )
            )
