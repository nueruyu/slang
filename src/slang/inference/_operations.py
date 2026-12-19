"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, replace

from slang.scoring import operation_fit
from slang.semantic import SemanticSpace, branch_affinity, membership_levels

from .slots import Formation


@dataclass(frozen=True)
class Effect:
    kind: str
    target: str
    attribute: str
    value: str | None = None
    exclusion: str | None = None

    @property
    def key(self) -> tuple[str, str]:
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

    @property
    def viable(self) -> bool:
        """Check support before multiplication can underflow to zero."""
        return not self.conflicts and all(any(r.levels) for r in self.requirements)

    @property
    def score(self) -> float:
        if self.conflicts:
            return 0.0
        return operation_fit(r.levels for r in dict.fromkeys(self.requirements))


def interpret(item: Formation, space: SemanticSpace) -> Interpretation:
    if not item.complete:
        raise ValueError("Incomplete formation")
    requirements = []
    comparisons = []
    conflicts = set()
    effects: dict[Formation, Effect] = {}
    visited: set[Formation] = set()

    def visit(node: Formation) -> dict[str, str]:
        if node in visited:
            return {}
        visited.add(node)
        children = node.arguments
        roles: dict[str, str] = {}
        bindings = [visit(child) if child else {} for child in children]
        for bound in bindings:
            for key, value in bound.items():
                if key in roles:
                    conflicts.add(key)
                roles[key] = value
        op = node.source.binding.operation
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
                roles[op.role] = operand.head.concept.id
            return roles
        if op.kind == "negate":
            if (
                operand not in effects
                or effects[operand].kind != "assign"
                or effects[operand].value is None
            ):
                conflicts.add(op.role)
            else:
                inner = effects[operand]
                effects[node] = replace(inner, kind="negate", exclusion=op.role)
                del effects[operand]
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
                score = branch_affinity(space, edge.target, edge.value, op.compare_on)
                if score is not None:
                    comparisons.append(
                        Comparison(edge.target, edge.value, op.compare_on, score)
                    )
            effects[operand] = replace(edge, attribute=op.attribute)
            return roles

        assert op.target is not None and op.attribute is not None
        target = children[op.target]
        if target is None:
            return roles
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
                value = operand.head.concept.id
        effects[node] = Effect(op.kind, target.head.concept.id, op.attribute, value)
        return {}

    visit(item)
    result = _compatible_effects(tuple(effects.values()), conflicts)
    return Interpretation(
        item,
        result,
        tuple(requirements),
        frozenset(conflicts),
        tuple(comparisons),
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
