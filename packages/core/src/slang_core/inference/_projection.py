"""Project semantic operations, including the roles of their operands."""

from slang_core.relational import Formula
from slang_core.semantic import Composition, Meaning, SemanticSpace

from ._operations import interpret
from .slots import Formation


def project(tree: Formation, space: SemanticSpace) -> Meaning:
    if not tree.complete:
        raise ValueError("Cannot project an incomplete formation")
    if tree.shape.formula is not None:
        arguments = {
            i: project(child, space)
            for i, child in enumerate(tree.arguments)
            if child is not None
        }

        def evaluate(term: Formula | int) -> Meaning:
            if isinstance(term, int):
                return arguments[term]
            return evaluate(term.left).combine(evaluate(term.right), term.operation)

        return evaluate(tree.shape.formula)

    reading = interpret(tree, space)
    if not reading.viable:
        raise ValueError("Cannot project conflicting effects")
    if reading.effects:
        result = Meaning(())
        for category, edges in (
            ("effect", reading.effects),
            ("expect", reading.expectations),
        ):
            for index, edge in enumerate(edges):
                prefix = (category, str(index), edge.kind, edge.attribute)
                for role, term in (("target", edge.target), ("value", edge.value)):
                    if term is not None:
                        part = Meaning.from_term(space, term).under(*prefix, role)
                        result = result.combine(part, "add")
        return result
    if isinstance(reading.expression, Composition) and (
        reading.expression.changes or not tree.arguments
    ):
        return Meaning.from_term(space, reading.expression)

    result = Meaning.from_term(space, tree.source.concept.id)
    for index, child in enumerate(tree.arguments):
        if child is not None:
            slot = tree.shape.slots[index]
            part = project(child, space).under("slot", slot.name or str(index))
            result = result.combine(part, "add")
    return result
