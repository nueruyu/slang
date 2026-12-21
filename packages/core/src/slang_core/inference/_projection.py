"""Compose bound operations independently of their memory effects."""

from slang_core.relational import Formula, ResultKind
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


def project(
    tree: Formation,
    space: SemanticSpace,
    term: Composition,
    children: dict[Formation, Meaning],
) -> Meaning:
    if tree.shape.formula is not None:

        def evaluate(part: Formula | int) -> Meaning:
            if isinstance(part, int):
                return children[tree.arguments[part]]
            if part.operation in {"input", "memory"}:
                return (
                    evaluate(part.left)
                    if part.left is not None
                    else Meaning.from_term(space, term)
                )
            left = evaluate(part.left)
            if part.operation == "not":
                return left.negate()
            return left.combine(evaluate(part.right), part.operation)

        return evaluate(tree.shape.formula)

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
