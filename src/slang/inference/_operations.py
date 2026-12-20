"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, replace

from slang.memory import Address
from slang.scoring import operation_fit
from slang.semantic import (
    Composition,
    Exclusion,
    Property,
    ResultKind,
    SemanticSpace,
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
    for item in items:
        if item.complete:
            results.append(interpret(item, space))
        elif value := _unbound(item):
            results.append(Interpretation(item, (), (), frozenset(), expression=value))
    return tuple(results)


def interpret(item: Formation, space: SemanticSpace) -> Interpretation:
    if not item.complete:
        raise ValueError("Incomplete formation")
    requirements = []
    comparisons = []
    conflicts = set()
    effects: dict[Formation, Effect] = {}
    terms: dict[Formation, Composition] = {}
    statements: set[Formation] = set()

    def reference(node: Formation) -> str | Composition:
        term = terms[node]
        return term if term.properties else term.base

    def visit(
        node: Formation, *, predicate: bool = False
    ) -> dict[str, str | Composition]:
        if node in terms:
            return {}
        children = node.arguments
        roles: dict[str, str | Composition] = {}
        op = node.source.binding.operation
        bindings = [
            visit(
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
        terms[node] = (
            terms[forwarded] if forwarded else Composition(node.head.concept.id)
        )
        if forwarded in statements or (
            op and op.result_kind in {ResultKind.STATEMENT, ResultKind.QUERY}
        ):
            statements.add(node)
        for bound in bindings:
            for key, value in bound.items():
                if key in roles:
                    conflicts.add(key)
                roles[key] = value
        if op is None:
            return roles
        for rules, source in ((op.requires, False), (op.requires_source, True)):
            for index, axis in rules:
                child = children[index]
                if child:
                    concept = (child.source if source else child.head).concept.id
                    requirements.append(
                        Requirement(
                            concept, axis, membership_levels(space, concept, axis)
                        )
                    )

        operand = children[op.operand] if op.operand is not None else node
        if op.kind == "bind":
            assert op.role is not None
            if operand:
                roles[op.role] = reference(operand)
            return roles
        if op.kind == "negate":
            inner = effects.pop(operand, None)
            if (
                inner is None
                or inner.kind not in {"assign", "negate"}
                or inner.value is None
                or forwarded in statements
            ):
                conflicts.add(op.role)
                return roles
            value = inner.value
            if inner.kind == "negate":
                value = Exclusion(inner.exclusion, value)
            if predicate:
                effects[node] = replace(
                    inner, kind="negate", exclusion=op.role, value=value
                )
            else:
                try:
                    terms[node] = terms[node].modified(
                        inner.attribute, Exclusion(op.role, value)
                    )
                except ValueError:
                    conflicts.add(inner.attribute)
            return roles
        if op.kind == "apply":
            if operand not in effects:
                conflicts.add(node.source.concept.id)
            return roles
        if op.kind == "redirect":
            if operand not in effects:
                conflicts.add(op.attribute)
                return roles
            edge = effects[operand]
            if op.compare_on and edge.value is not None:
                left = (
                    edge.target.base
                    if isinstance(edge.target, Composition)
                    else edge.target
                )
                right = (
                    edge.value.base
                    if isinstance(edge.value, Composition)
                    else edge.value
                )
                score = branch_affinity(space, left, right, op.compare_on)
                if score is not None:
                    comparisons.append(Comparison(left, right, op.compare_on, score))
            effects[operand] = replace(edge, attribute=op.attribute)
            return roles

        assert op.target is not None and op.attribute is not None
        target = children[op.target]
        if target is None:
            return roles
        if op.kind == "compose" and not predicate:
            # A completed statement or a read cannot become an expression
            # merely because it forwards a grammatical noun.
            if target in statements or terms[target].base != node.head.concept.id:
                conflicts.add(op.attribute)
                return {}
            try:
                terms[node] = terms[target].modified(
                    op.attribute, node.source.concept.id
                )
            except ValueError:
                conflicts.add(op.attribute)
            return {}
        value = None
        if op.kind != "read":
            if op.role is not None:
                scope = roles if op.operand is None else bindings[op.operand]
                value = scope.get(op.role)
                if op.role in roles and value is None:
                    conflicts.add(op.role)
            elif op.operand is None:
                value = node.source.concept.id
            elif operand:
                value = reference(operand)
        kind = "assign" if op.kind == "compose" else op.kind
        effects[node] = Effect(kind, reference(target), op.attribute, value)
        return {}

    visit(item)
    result = _compatible_effects(tuple(effects.values()), conflicts)
    return Interpretation(
        item,
        result,
        tuple(requirements),
        frozenset(conflicts),
        tuple(comparisons),
        terms[item]
        if not result and item not in statements and not conflicts
        else None,
    )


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
