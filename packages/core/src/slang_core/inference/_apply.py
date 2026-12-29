"""Bind operands, evaluate expressions, then publish their branch-local values."""

from itertools import product

from slang_core.common import UNION, substitute, variables
from slang_core.memory import Calculation, Presence, pack
from slang_core.semantic import SemanticVector, evaluate


def apply_plan(state, plan, local):
    heap = state.heap
    present = plan.fresh | {
        subject
        for subject, _, _ in plan.initial
        if heap.is_temporary(subject)
        or (subject in heap.conditional and local.get((subject, Presence())) is None)
    }
    seed = {(s, Presence()): s for s in present}
    for subject, axis, _ in plan.initial:
        if subject in present:
            values = (
                heap.origin(subject)
                .materialize(subject)
                .resolved_attributes(heap.space.concepts)
            )
            seed[subject, axis] = _stored_field(
                heap, (subject, axis), values.field(axis), local
            )
    updates = [row for row in plan.initial if row[0] not in present]
    joined = {e.key for e in plan.operations if e.is_union}
    initial = [row for row in updates if row[:2] not in joined]
    combined = [row for row in updates if row[:2] in joined]
    for setup in _evaluate(heap, local | seed, (), initial):
        for writes in _evaluate(heap, local | seed | setup, plan.operations, combined):
            yield seed | setup | writes


def _evaluate(heap, local, operations, initial):
    groups = {}
    for subject, axis, values in initial:
        groups.setdefault((subject, axis), ([], []))[0].append(values)
    for operation in operations:
        groups.setdefault(operation.key, ([], []))[1].append(operation)
    for rows in product(
        *(_field(heap, local, key, *group) for key, group in groups.items())
    ):
        yield {k: v for row in rows for k, v in row.items()}


def _resolve_values(heap, refs):
    coordinates = {}
    for ref, weight in refs.coordinates.items():
        for coordinate, value in heap.meaning(ref).coordinates.items():
            coordinates[coordinate] = coordinates.get(coordinate, 0) + weight * value
    return SemanticVector(coordinates)


def _stored_field(heap, key, result, local):
    value = pack(result)
    if value is None and heap.field(*key, local | {key: None}).coordinates:
        return frozenset()
    return value


def _field(heap, local, key, initial, operations):
    current = heap.field(*key, local)
    calculated = bool(operations and operations[0].calculated)
    if (
        any("left" in variables(op.kind) for op in operations)
        and not current.coordinates
        and not heap.has_attribute(*key, local)
    ):
        return
    if any(
        op.kind == "input"
        and any(
            ref is not None and not heap.has_attribute(ref, op.attribute, local)
            for ref in (op.target, op.value)
        )
        for op in operations
    ):
        return
    expression, bindings = _operands(heap, current, initial, operations, calculated)
    for result in evaluate(expression, **bindings):
        if calculated:
            op = operations[0]
            yield {
                key: heap.allocate(result, calculation=Calculation(op.kind, op.value))
            }
        elif result != current or any(op.kind == "input" for op in operations):
            yield {key: _stored_field(heap, key, result, local)}
        else:
            yield {}


def _operands(heap, current, initial, operations, calculated):
    """Choose the operand space before calling the common evaluator."""
    bindings = {"current": current}
    expression = "current"
    operands = [(UNION, value) for value in initial]
    operands.extend(
        (op.kind, SemanticVector({op.value: 1} if op.value is not None else {}))
        for op in operations
    )
    for i, (action, value) in enumerate(operands):
        name = f"value{i}"
        bindings[name] = value
        expression = substitute(
            action, current=expression, input=name, left=expression, right=name
        )
    if calculated:
        bindings = {
            name: _resolve_values(heap, bindings[name])
            for name in variables(expression)
        }
    return expression, bindings
