"""Compose bound operations independently of their memory effects."""

from slang_core.relational import ResultKind
from slang_core.semantic import Composition, Meaning, SemanticSpace

from .slots import Formation


def _role(tree, index, child):
    # Bind by operation, independently of surface slot names and ordering.
    for op in child.shape.operations:
        if op.result_kind is ResultKind.ROLE:
            return op.role
    for op in tree.shape.operations:
        if index == op.target:
            return "target"
        if index == op.operand:
            return op.role or "value"
        if index == op.predicate:
            return "predicate"
    return "target" if tree.shape.result == index else str(index)


def substitute(space, reading, operands):
    """Re-evaluate the operation, including nested formulas, before committing edits."""
    values = {}
    changed = set()
    for node, term, original in reading.components:
        if term in operands and node not in reading.statements:
            values[node] = operands[term]
        elif any(child in changed for child in node.arguments):
            values[node] = project(node, space, term, values)
        else:
            values[node] = original
            continue
        changed.add(node)
    return values.get(reading.formation, reading.meaning)


def _negate_predicate(value, node):
    """Follow the bound operand through wrappers, preserving its subject and operation."""
    while node is not None:
        wrapper = next(
            (op for op in node.shape.operations if op.predicate is not None), None
        )
        if wrapper is None:
            break
        node = node.arguments[wrapper.predicate]
    if node is not None:
        paths = set()
        for op in node.shape.operations:
            if op.operand is not None and (child := node.arguments[op.operand]):
                paths.add(("role", _role(node, op.operand, child)))
        if paths:
            for path in paths:
                value = value.negate(*path)
            return value
    if value.levels:
        for path in value.levels[0]:
            if path[:1] == ("attribute",):
                value = value.negate(*path)
    return value.negate()


def project(
    tree: Formation,
    space: SemanticSpace,
    term: Composition,
    children: dict[Formation, Meaning],
) -> Meaning:
    if tree.shape.formula is not None:
        predicate = any(op.formula for op in tree.shape.operations)
        if predicate and term.changes:
            return Meaning.from_term(space, term)

        def negate(value):
            if predicate:
                return _negate_predicate(value, tree.arguments[tree.shape.formula.left])
            return value.negate()

        return tree.shape.formula.evaluate(
            lambda i: children[tree.arguments[i]], negate, Meaning.combine
        )

    if not tree.shape.operations and isinstance(tree.shape.result, int):
        target = tree.arguments[tree.shape.result]
        if target is not None:
            return children[target]

    if not tree.arguments or (
        term.changes
        and tree.shape.operations
        and all(op.result_kind is ResultKind.EXPRESSION for op in tree.shape.operations)
    ):
        return Meaning.from_term(space, term)

    result = Meaning.from_term(space, tree.source.concept.id)
    for index, child in enumerate(tree.arguments):
        if child is not None:
            part = children[child].under("role", _role(tree, index, child))
            result = result.combine(part, "add")
    return result
