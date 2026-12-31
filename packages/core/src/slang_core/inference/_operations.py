"""Compile each complete interpretation independently, without writing memory."""

from dataclasses import dataclass, field, replace
from itertools import islice

from slang_core.common import substitute, variables
from slang_core.memory import Address, OwnershipContext
from slang_core.possibility import combinations
from slang_core.relational import Operation, ResultKind
from slang_core.scoring import Comparison
from slang_core.semantic import (
    Composition,
    SemanticSpace,
    SemanticVector,
    TurnProjections,
    evaluate,
)

from ._bound_operation import BoundOperation
from ._operands import OperandRequirement, weigh_interpretations
from ._writes import _compatible_writes
from .slots import Formation


@dataclass(frozen=True)
class Interpretation:
    formation: Formation | None
    operations: tuple[BoundOperation, ...]
    conflicts: frozenset[str]
    comparisons: tuple[Comparison, ...] = ()
    expression: Composition | frozenset[BoundOperation] | None = None
    expectations: tuple[BoundOperation, ...] = ()

    verifying: bool = field(default=False, kw_only=True)
    requirements: tuple[OperandRequirement, ...] = field(default=(), kw_only=True)
    operand_log_weight: float = field(default=0.0, kw_only=True)
    relation_evaluated: bool = field(default=False, kw_only=True)
    relation_world: OwnershipContext | None = field(default=None, kw_only=True)
    inferred_attributes: frozenset[OperandRequirement] = field(
        default=frozenset(), kw_only=True
    )

    @classmethod
    def of(cls, *operations: BoundOperation) -> "Interpretation":
        conflicts = set()
        checked = _compatible_writes(operations, conflicts)
        return cls(None, checked, frozenset(conflicts))

    @property
    def log_prior(self) -> float:
        return (
            self.formation.log_prior if self.formation else 0.0
        ) + self.operand_log_weight

    @property
    def result_kind(self) -> ResultKind:
        if self.verifying:
            return ResultKind.VERIFY
        if any(e.kind == "read" for e in self.operations):
            return ResultKind.QUERY
        return ResultKind.STATEMENT if self.operations else ResultKind.EXPRESSION

    @property
    def viable(self) -> bool:
        return not self.conflicts


def _compose(edge, operations):
    """Evaluate a composed operand expression and retain every outcome."""
    if not operations:
        yield edge.kind
        return
    operand = substitute(edge.kind, current=0) if edge.kind != "read" else "input"
    initial = (
        tuple(evaluate(operand, input=SemanticVector({edge.attribute: 1})))
        if edge.kind != "read" and not edge.calculated
        else ()
    )
    scope = edge.kind
    transformed_scope = None
    for op in operations:
        if op.action is None:
            continue
        if edge.kind == "read":
            return
        if op.transform is None:
            scope = op.action
        else:
            operand = substitute(op.transform, input=operand)
            transformed_scope = op.action
    if transformed_scope is None:
        yield scope
        return
    for result in evaluate(operand, input=SemanticVector({edge.attribute: 1})):
        coefficient = result.coordinates.get(edge.attribute, 0)
        expression = "input" if coefficient == 1 else ("multiply", "input", coefficient)
        yield (
            scope
            if len(initial) == 1 and result == initial[0]
            else substitute(transformed_scope, input=expression)
        )


@dataclass(frozen=True)
class _Predicate:
    """Compose nested operators on the selected operand before binding a field."""

    source: tuple[BoundOperation, ...]
    operations: tuple[Operation, ...] = ()

    def apply(self, op: Operation) -> "_Predicate":
        if op.action is None and not op.attribute:
            return self
        return _Predicate(self.source, (*self.operations, op))

    def alternatives(self):
        choices = []
        for edge in self.source:
            axis = next(
                (op.attribute for op in reversed(self.operations) if op.attribute),
                edge.attribute,
            )
            choices.append(
                tuple(
                    replace(edge, kind=kind, attribute=axis)
                    for kind in _compose(edge, self.operations)
                )
            )
        yield from combinations(choices)


def _modifier(
    node: Formation, space: SemanticSpace, target: Address | Composition, op: Operation
) -> _Predicate:
    return _Predicate(
        tuple(
            BoundOperation(
                substitute(op.action, input=("multiply", "input", weight))
                if weight != 1
                else op.action,
                target,
                axis,
                value,
            )
            for (axis, value), weight in node.source.concept.signed_properties(
                space.concepts
            ).items()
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


def _properties(node, space):
    for edges in _open_predicate(node, space).alternatives():
        yield frozenset(replace(e, target=None) for e in edges)


def interpret_all(items, space: SemanticSpace) -> tuple[Interpretation, ...]:
    results = []
    projections = TurnProjections(space)
    for item in items:
        if item.complete:
            results.extend(compile_formation(item, projections))
        else:
            for value in _properties(item, space):
                if value:
                    results.append(
                        Interpretation(item, (), frozenset(), expression=value)
                    )
    return weigh_interpretations(results, space)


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
    return tuple(iter_formation(item, projections))


def iter_formation(item, projections):
    """Compute a selected formation's semantic alternatives only on demand."""
    if not item.complete:
        raise ValueError("Incomplete formation")
    paths = [iter(({},))]
    while paths:
        selected = next(paths[-1], None)
        if selected is None:
            paths.pop()
            continue
        compiler = _Compiler(projections, choices=selected)
        yield compiler.compile(item)
        paths.extend(compiler.alternatives)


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
        self.regions = {}
        self.alternatives = []
        self.projections = projections
        self.space = projections.space
        self.connection = connection
        self.comparisons: list[Comparison] = []
        self.expectations = []
        self.requirements = []
        self.conflicts: set[str] = set()
        self.operations: dict[Formation, _Predicate] = {}
        self.terms: dict[Formation, Composition] = {}
        self.statements: set[Formation] = set()

    def compile(self, item: Formation) -> Interpretation:
        self.visit(item)
        result = _compatible_writes(
            tuple(
                edge
                for node, group in self.operations.items()
                for edge in self.resolve(node, group)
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
            tuple(self.expectations),
            requirements=tuple(self.requirements),
        )

    def reference(self, node: Formation) -> str | Composition:
        term = self.terms[node]
        return term if term.attributes else node.head.concept.id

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
        if operations and not predicate:
            for index, child in enumerate(children):
                if child is not None and not any(
                    op.predicate == index for op in operations
                ):
                    self._require_operand(node, child, frozenset())
        for index, (slot, child) in enumerate(
            zip(node.shape.slots, children, strict=True)
        ):
            # Forwarding an operand unchanged supplies no additional evidence.
            if (
                child is not None
                and not operations
                and (slot.weights or index != result)
            ):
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
            operand = self.operations.pop(children[op.predicate], _Predicate(()))
            group = operand.apply(op)
            if op.compare_on:
                for edge in operand.source:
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
                        BoundOperation(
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
                BoundOperation(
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
        if predicate:
            self.operations[node] = group
            return
        edges = self.resolve(node, group)
        if edges:
            target_slot = node.shape.result if op.predicate is not None else op.target
            target = (
                node.arguments[target_slot] if isinstance(target_slot, int) else None
            )
            if target is not None:
                self._require_operand(
                    node, target, frozenset(edge.attribute for edge in edges)
                )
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
                    or (edge.value is not None and not isinstance(edge.value, str))
                    or edge.calculated
                ):
                    self.conflicts.add(edge.attribute)
                else:
                    self._modify(node, edge)
        else:
            previous = self.operations.get(node)
            self.operations[node] = (
                group
                if previous is None
                else _Predicate((*self.resolve(node, previous), *edges))
            )
        return

    def _require_operand(self, node, target, attributes):
        requirement = OperandRequirement(
            node.source.key,
            target.extent,
            self.reference(target),
            attributes,
            target.source.novel,
        )
        for index, previous in enumerate(self.requirements):
            if (previous.operation, previous.target) == (
                requirement.operation,
                requirement.target,
            ):
                self.requirements[index] = replace(
                    previous, attributes=previous.attributes | attributes
                )
                return
        self.requirements.append(requirement)

    def choose(self, key, outcomes):
        source = iter(outcomes)
        first = next(source, None)
        second = next(source, None)
        if second is None:
            return first
        if key in self.choices:
            index = self.choices[key]
            if index < 2:
                return (first, second)[index]
            return next(islice(source, index - 2, None), None)
        prior = dict(self.choices)

        def remaining():
            yield prior | {key: 1}
            for index, _ in enumerate(source, 2):
                yield prior | {key: index}

        self.alternatives.append(remaining())
        self.choices[key] = 0
        return first

    def resolve(self, node, group):
        selected = self.choose((node, "operand", group), group.alternatives())
        if selected is None:
            self.conflicts.add(node.source.concept.id)
            return ()
        return selected

    def _modify(self, node, edge):
        # Replay the formation for each choice so comparisons, queries and
        # subsequent predicates all see the same construction.
        term = self.terms[node]
        region = node.head, edge.attribute
        if not edge.is_union:
            self.regions[region] = self.regions.get(region, 0) + 1
        key = node.head, edge.attribute, edge.value, self.regions.get(region, 0)
        outcomes = term.modifications(
            edge.attribute, edge.value, edge.kind, concepts=self.space.concepts
        )
        self.terms[node] = self.choose(key, outcomes)

    def _compare(self, edge: BoundOperation, axis: str) -> None:
        if isinstance(edge.target, (str, Composition)) and isinstance(
            edge.value, (str, Composition)
        ):
            self.comparisons.extend(
                self.connection(
                    self.projections, edge.target, edge.value, ((axis, 1.0),)
                )
            )
