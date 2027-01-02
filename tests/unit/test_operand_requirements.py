"""Operand requirements report ownership without recognizing concepts."""

import pytest
from slang_core.models.relational import OperandRequirement
from slang_core.models.semantic import Composition, Concept, SemanticSpace


@pytest.fixture
def space():
    return SemanticSpace(
        [
            Concept("color"),
            Concept("red"),
            Concept("blue"),
            Concept("physical", attributes={"color": frozenset()}),
            Concept("cup", {"physical"}),
            Concept("red_cup", {"physical"}, attributes={"color": {"red"}}),
            Concept("blue_cup", {"physical"}, attributes={"color": {"blue"}}),
            Concept("unknown"),
        ]
    )


def requirement(term):
    return OperandRequirement(
        "apply-color", frozenset({"input"}), term, frozenset({"color"})
    )


@pytest.mark.parametrize("term", ["cup", "red_cup", "blue_cup"])
def test_ownership_includes_empty_and_inherited_fields(space, term):
    assert requirement(term).fitness(space) == 1
    assert requirement("unknown").fitness(space) == 0


def test_composed_operands_include_their_worlds_learned_fields(space):
    from dataclasses import replace

    from slang_core.implementations.storage import ConceptHeap

    heap = ConceptHeap(space.concepts)
    req = replace(requirement("unknown"), meaning=Composition({"unknown"}))
    assert req.fitness(space, heap=heap, local={}) == 0
    assert req.fitness(space, heap=heap, local={("unknown", "color"): frozenset()}) == 1
    assert req.fitness(space, heap=heap, local={}) == 0
