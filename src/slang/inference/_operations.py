"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, replace

from slang.memory import Address
from slang.scoring import operation_fit
from slang.semantic import (
    Composition,
    Exclusion,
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
    value: Address | Composition | Exclusion | None = None
    exclusion: str | None = None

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
    left: str
    right: str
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
    if op.kind == "compose" and len(node.arguments) == 1:
        return Property(op.attribute, node.source.concept.id)
    if op.kind == "negate" and (child := node.arguments[op.operand]):
        if inner := _unbound(child):
            return Property(inner.axis, Exclusion(op.role, inner.value))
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
        return term if term.properties else term.base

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
                predicate=bool(
                    op
                    and op.kind in {"apply", "redirect", "negate"}
                    and op.operand == index
                ),
            )
            if child
            else {}
            for index, child in enumerate(children)
        ]
        result = node.shape.result
        forwarded = children[result] if isinstance(result, int) else None
        self.terms[node] = (
            self.terms[forwarded] if forwarded else Composition(node.head.concept.id)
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
        operand = children[op.operand] if op.operand is not None else node
        if op.kind == "bind":
            assert op.role is not None
            if operand:
                roles[op.role] = self.reference(operand)
            return roles
        if op.kind == "negate":
            self._negate(op, node, operand, forwarded, predicate)
            return roles
        if op.kind == "apply":
            if operand not in self.effects:
                self.conflicts.add(node.source.concept.id)
            return roles
        if op.kind == "redirect":
            self._redirect(op, operand)
            return roles

        assert op.target is not None and op.attribute is not None
        target = children[op.target]
        if target is None:
            return roles
        if op.kind == "compose" and not predicate:
            # A completed statement or a read cannot become an expression
            # merely because it forwards a grammatical noun.
            if (
                target in self.statements
                or self.terms[target].base != node.head.concept.id
            ):
                self.conflicts.add(op.attribute)
                return {}
            try:
                self.terms[node] = self.terms[target].modified(
                    op.attribute, node.source.concept.id
                )
            except ValueError:
                self.conflicts.add(op.attribute)
            return {}
        value = None
        if op.kind != "read":
            if op.role is not None:
                scope = roles if op.operand is None else bindings[op.operand]
                value = scope.get(op.role)
                if op.role in roles and value is None:
                    self.conflicts.add(op.role)
            elif op.operand is None:
                value = node.source.concept.id
            elif operand:
                value = self.reference(operand)
        kind = "assign" if op.kind == "compose" else op.kind
        self.effects[node] = Effect(kind, self.reference(target), op.attribute, value)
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
                        else self.projections.observations(self.terms[child], axis)
                    )
                    self.requirements.append(Requirement(concept, axis, observations))

    def _negate(
        self,
        op: Operation,
        node: Formation,
        operand: Formation | None,
        forwarded: Formation | None,
        predicate: bool,
    ) -> None:
        inner = self.effects.pop(operand, None)
        if (
            inner is None
            or inner.kind not in {"assign", "negate"}
            or inner.value is None
            or forwarded in self.statements
        ):
            self.conflicts.add(op.role)
            return
        value = inner.value
        if inner.kind == "negate":
            value = Exclusion(inner.exclusion, value)
        if predicate:
            self.effects[node] = replace(
                inner, kind="negate", exclusion=op.role, value=value
            )
        else:
            try:
                self.terms[node] = self.terms[node].modified(
                    inner.attribute, Exclusion(op.role, value)
                )
            except ValueError:
                self.conflicts.add(inner.attribute)

    def _redirect(self, op: Operation, operand: Formation | None) -> None:
        if operand not in self.effects:
            self.conflicts.add(op.attribute)
            return
        edge = self.effects[operand]
        if op.compare_on and isinstance(edge.value, (str, Composition)):
            left = (
                edge.target.base
                if isinstance(edge.target, Composition)
                else edge.target
            )
            right = (
                edge.value.base if isinstance(edge.value, Composition) else edge.value
            )
            if isinstance(edge.target, Composition) or isinstance(
                edge.value, Composition
            ):
                score = branch_affinity(
                    self.space,
                    self.projections.vector(edge.target),
                    self.projections.vector(edge.value),
                    op.compare_on,
                )
            else:
                score = branch_affinity(self.space, left, right, op.compare_on)
            if score is not None:
                self.comparisons.append(Comparison(left, right, op.compare_on, score))
        self.effects[operand] = replace(edge, attribute=op.attribute)


def _compatible_effects(
    effects: tuple[Effect, ...], conflicts: set[str]
) -> tuple[Effect, ...]:
    """A positive assignment already entails exclusions of other values."""
    assignments = {e.key: e.value for e in effects if e.kind == "assign"}
    writes = {}
    result = []
    for effect in effects:
        assigned = assignments.get(effect.key)
        if (
            effect.kind == "negate"
            and assigned is not None
            and assigned != effect.value
        ):
            continue
        if effect.kind != "read" and writes.setdefault(effect.key, effect) != effect:
            conflicts.add(effect.attribute)
        result.append(effect)
    return tuple(result)
