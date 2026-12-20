"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, replace

from slang.memory import Address
from slang.scoring import operation_fit
from slang.semantic import (
    Composition,
    Operation,
    Property,
    ResultKind,
    SemanticSpace,
    TurnProjections,
    branch_affinity,
    membership_levels,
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
class Requirement:
    concept: str
    axis: str
    observations: tuple[tuple[int, float], ...]

    @property
    def levels(self) -> tuple[float, ...]:
        return tuple(value for _, value in self.observations)


@dataclass(frozen=True)
class Comparison:
    left: str | Composition
    right: str | Composition
    axis: str
    affinity: float


@dataclass(frozen=True)
class Interpretation:
    formation: Formation
    effects: tuple[Effect, ...]
    requirements: tuple[Requirement, ...]
    conflicts: frozenset[str]
    comparisons: tuple[Comparison, ...] = ()
    expression: Composition | Property | None = None

    @property
    def viable(self) -> bool:
        """Check support before multiplication can underflow to zero."""
        return not self.conflicts and all(any(r.levels) for r in self.requirements)

    @property
    def score(self) -> float:
        if self.conflicts:
            return 0.0
        return operation_fit(r.levels for r in dict.fromkeys(self.requirements))


def _unbound(node: Formation) -> Property | None:
    """A unary predicate may be evaluated as a value before receiving a subject."""
    op = node.source.binding.operation
    if op is None or op.result_kind is not ResultKind.EXPRESSION:
        return None
    slot = node.shape.result
    if not isinstance(slot, int) or node.arguments[slot] is not None:
        return None
    if op.predicate is None:
        return Property(op.attribute, node.source.concept.id, op.action)
    if (child := node.arguments[op.predicate]) and (inner := _unbound(child)):
        if action := op.transform(inner.action):
            return Property(op.attribute or inner.axis, inner.value, action)
    return None


def interpret_all(items, space: SemanticSpace) -> tuple[Interpretation, ...]:
    results = []
    projections = TurnProjections(space)
    for item in items:
        if item.complete:
            results.append(_interpret(item, projections))
        elif value := _unbound(item):
            results.append(Interpretation(item, (), (), frozenset(), expression=value))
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
        self.requirements: list[Requirement] = []
        self.comparisons: list[Comparison] = []
        self.conflicts: set[str] = set()
        self.effects: dict[Formation, Effect] = {}
        self.terms: dict[Formation, Composition] = {}
        self.statements: set[Formation] = set()

    def compile(self, item: Formation) -> Interpretation:
        self.visit(item)
        result = _compatible_effects(tuple(self.effects.values()), self.conflicts)
        return Interpretation(
            item,
            result,
            tuple(self.requirements),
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
            self.requirements.extend(previous.requirements)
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
        self._require(op, children)
        if op.result_kind is ResultKind.ROLE:
            operand = children[op.operand]
            if operand:
                roles[op.role] = self.reference(operand)
            return roles

        if op.predicate is not None:
            edge = self.effects.pop(children[op.predicate], None)
            if edge is None or (action := op.transform(edge.kind)) is None:
                self.conflicts.add(node.source.concept.id)
                return {}
            if op.compare_on:
                self._compare(edge, op.compare_on)
            edge = replace(edge, kind=action, attribute=op.attribute or edge.attribute)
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
            edge = Effect(op.action, self.reference(target), op.attribute, value)

        if edge.value is None and edge.kind not in {"read", "assign"}:
            self.conflicts.add(edge.attribute)
        elif op.result_kind is ResultKind.EXPRESSION and not predicate:
            if forwarded in self.statements or not isinstance(edge.value, str):
                self.conflicts.add(edge.attribute)
            else:
                self.terms[node] = self.terms[node].modified(
                    edge.attribute, edge.value, edge.kind
                )
        else:
            self.effects[node] = edge
        return {}

    def _require(self, op: Operation, children: tuple[Formation | None, ...]) -> None:
        for rules, source in ((op.requires, False), (op.requires_source, True)):
            for index, axis in rules:
                child = children[index]
                if child:
                    concept = (child.source if source else child.head).concept.id
                    observations = (
                        membership_levels(self.space, concept, axis)
                        if source
                        else self.projections.observations(self.reference(child), axis)
                    )
                    self.requirements.append(Requirement(concept, axis, observations))

    def _compare(self, edge: Effect, axis: str) -> None:
        if isinstance(edge.value, (str, Composition)):
            left, right = edge.target, edge.value
            if isinstance(edge.target, Composition) or isinstance(
                edge.value, Composition
            ):
                score = branch_affinity(
                    self.space,
                    self.projections.vector(edge.target),
                    self.projections.vector(edge.value),
                    axis,
                )
            else:
                score = branch_affinity(self.space, left, right, axis)
            if score is not None:
                self.comparisons.append(Comparison(left, right, axis, score))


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
