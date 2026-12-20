"""Compose bound operations independently of their memory effects."""

from slang_core.relational import Formula, ResultKind
from slang_core.semantic import Composition, Meaning, SemanticSpace

from .slots import Formation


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
            return evaluate(part.left).combine(evaluate(part.right), part.operation)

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
            slot = tree.shape.slots[index]
            part = children[child].under("slot", slot.name or str(index))
            result = result.combine(part, "add")
    return result
